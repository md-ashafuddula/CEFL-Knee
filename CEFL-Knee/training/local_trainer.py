import copy
import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from data import PLANE_TO_INDEX
from utils import get_logger
from .losses import build_classification_loss, fedprox_term, fedproto_loss, MOONContrastiveLoss

def _compute_pos_weight(loader, cfg: dict, device: str) -> Optional[torch.Tensor]:
    train_cfg = cfg.get('training', {})
    if not train_cfg.get('use_class_weights', False):
        return None
    labels = loader.dataset.labels
    cap = float(train_cfg.get('pos_weight_cap', 10.0))
    weights = []
    for col in range(labels.shape[1]):
        n_pos = int((labels[:, col] == 1).sum())
        n_neg = int((labels[:, col] == 0).sum())
        if n_pos == 0 or n_neg == 0:
            weights.append(1.0)
            continue
        w = float(n_neg) / float(n_pos)
        weights.append(min(w, cap) if cap > 0 else w)
    return torch.tensor(weights, device=device)

def _snapshot_trainable(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad and p.is_floating_point()}

def _unlabeled_row_masks(model: nn.Module, loader) -> Dict[str, torch.Tensor]:
    labels = getattr(getattr(loader, 'dataset', None), 'labels', None)
    if labels is None:
        return {}
    unlabeled = torch.tensor([not bool((labels[:, t] != -1).any()) for t in range(labels.shape[1])])
    if not unlabeled.any():
        return {}
    named = dict(model.named_parameters())
    masks = {}
    if 'classifier.weight' in named:
        masks['classifier.weight'] = unlabeled.unsqueeze(1).expand_as(named['classifier.weight']).clone()
    if 'classifier.bias' in named:
        masks['classifier.bias'] = unlabeled.clone()
    return masks

def _apply_scaffold_correction(model, global_control, client_control, frozen_masks=None) -> None:
    if global_control is None or client_control is None:
        return
    for name, p in model.named_parameters():
        if p.grad is None or not p.requires_grad:
            continue
        gc, cc = global_control.get(name), client_control.get(name)
        if gc is not None and cc is not None:
            corr = gc.to(p.grad.device) - cc.to(p.grad.device)
            if frozen_masks and name in frozen_masks:
                corr = corr.masked_fill(frozen_masks[name].to(corr.device), 0.0)
            p.grad.data.add_(corr)

def _update_client_control(old_control, global_control, w_before, w_after, parameter_lrs: Dict[str, float], num_local_steps: int,
                           frozen_masks=None) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    new_ci, delta = {}, {}
    if num_local_steps <= 0:
        return dict(old_control or {}), {}
    for k, w_old in w_before.items():
        denom = num_local_steps * max(float(parameter_lrs[k]), 1e-12)
        w_new = w_after.get(k)
        if w_new is None:
            continue
        old_ci = (old_control or {}).get(k, torch.zeros_like(w_old))
        gc = (global_control or {}).get(k, torch.zeros_like(w_old))
        c_new = old_ci - gc + (w_old - w_new) / denom
        if frozen_masks and k in frozen_masks:
            c_new = torch.where(frozen_masks[k].to(c_new.device), old_ci, c_new)
        new_ci[k] = c_new.detach().cpu().clone()
        delta[k] = (c_new - old_ci).detach().cpu().clone()
    return new_ci, delta

def run_local_epochs(
    model: nn.Module,
    loader,
    plane: str,
    client_id: str,
    cfg: dict,
    round_id: int,
    aggregator_name: str,
    extras: Dict[str, Any],
    device: str,
    global_protos: Optional[Dict[int, torch.Tensor]] = None,
    prev_local_state: Optional[Dict[str, torch.Tensor]] = None,
    scaffold_global_control: Optional[Dict[str, torch.Tensor]] = None,
    scaffold_client_control: Optional[Dict[str, torch.Tensor]] = None,
    global_weight_ref: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, Any]:
    training_cfg = cfg.get('training', {})
    fed_cfg = cfg.get('federated', {})
    epochs = int(fed_cfg.get('local_epochs', 1))
    lr = float(training_cfg.get('lr', 1.0e-4))
    weight_decay = float(training_cfg.get('weight_decay', 1.0e-5))
    grad_clip = float(training_cfg.get('grad_clip', 0.0))

    agg_block = fed_cfg.get(aggregator_name) if isinstance(fed_cfg.get(aggregator_name), dict) else {}
    opt_type = str(agg_block.get('optimizer') or training_cfg.get('optimizer', 'adam')).lower()
    momentum = float(agg_block.get('momentum', training_cfg.get('momentum', 0.0)))
    lr = float(agg_block.get('lr', lr))
    weight_decay = float(agg_block.get('weight_decay', weight_decay))
    grad_clip = float(agg_block.get('grad_clip', grad_clip))
    if aggregator_name in ('scaffold', 'fednova'):
        if opt_type != 'sgd' or momentum != 0.0 or weight_decay != 0.0:
            raise ValueError(f'{aggregator_name} requires plain SGD (momentum 0, weight_decay 0); got '
                             f'optimizer={opt_type} momentum={momentum} weight_decay={weight_decay}')
    frozen_masks = _unlabeled_row_masks(model, loader) if (aggregator_name == 'scaffold' and agg_block.get('mask_unlabeled_rows', False)) else {}
    if aggregator_name == 'scaffold' and grad_clip != 0.0:
        raise ValueError('scaffold requires grad_clip 0 so that the control-variate update stays exact')

    cls_loss_fn = build_classification_loss(cfg)
    pos_weight = _compute_pos_weight(loader, cfg, device=device)

    moon_loss_fn, moon_weight, global_ref_model, prev_local_model = None, 0.0, None, None
    if aggregator_name == 'moon':
        moon_weight = float(extras.get('contrastive_weight', 0.3))
        moon_loss_fn = MOONContrastiveLoss(temperature=float(extras.get('temperature', 0.5)))
        global_ref_model = copy.deepcopy(model).to(device).eval()
        for p in global_ref_model.parameters():
            p.requires_grad = False
        if prev_local_state:
            prev_local_model = copy.deepcopy(model).to(device).eval()
            prev_local_model.load_state_dict(prev_local_state, strict=True)
            for p in prev_local_model.parameters():
                p.requires_grad = False

    fedprox_mu = float(extras.get('mu', 0.0)) if aggregator_name == 'fedprox' else 0.0
    lambda_proto = float(extras.get('lambda_proto', 0.0)) if aggregator_name == 'fedproto' else 0.0

    trainable = [p for p in model.parameters() if p.requires_grad]
    clf_ids = {id(p) for p in model.classifier.parameters()}
    lora_mult = float(training_cfg.get('lora_lr_mult', 1.0))
    lora_ids = {id(p) for n, p in model.named_parameters() if 'lora_' in n} if lora_mult != 1.0 else set()
    groups = [
        {'params': [p for p in trainable if id(p) not in clf_ids and id(p) not in lora_ids], 'weight_decay': weight_decay},
        {'params': [p for p in trainable if id(p) in clf_ids], 'weight_decay': 0.0},
    ]
    if lora_ids:
        groups.append({'params': [p for p in trainable if id(p) in lora_ids], 'weight_decay': weight_decay, 'lr': lr * lora_mult})
    groups = [g for g in groups if g['params']]
    parameter_lrs = {name: float(next(g.get('lr', lr) for g in groups if any(p is par for par in g['params'])))
                     for name, p in model.named_parameters() if p.requires_grad}
    if aggregator_name == 'scaffold' and (opt_type != 'sgd' or momentum != 0):
        raise ValueError('SCAFFOLD control-variate update requires SGD with momentum=0 in this implementation')
    if opt_type == 'sgd':
        optimizer = torch.optim.SGD(groups, lr=lr, momentum=momentum)
    elif opt_type == 'adam':
        optimizer = torch.optim.Adam(groups, lr=lr)
    else:
        raise ValueError(f"Unsupported optimizer {opt_type!r}; supported: 'adam', 'sgd'")

    loss_cap = float(training_cfg.get('loss_magnitude_cap', 1e3))
    weight_cap = float(training_cfg.get('weight_magnitude_cap', 50.0))
    logit_clamp = float(training_cfg.get('logit_clamp', 30.0))
    w_before = _snapshot_trainable(model)

    log_cfg = cfg.get('logging', {}) or {}
    vlog = get_logger('train', verbose=True) if log_cfg.get('verbose', True) else None
    short_cid = client_id.replace('client_', 'C')

    num_local_steps = total_ce = total_proto = 0
    n_ce = skipped = consecutive_bad = 0
    last_loss = 0.0
    epoch_means: List[float] = []
    model.train()

    for _ in range(epochs):
        ep_sum, ep_n = 0.0, 0
        for imgs, labels, masks, _meta in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            masks = masks.to(device) if torch.is_tensor(masks) else torch.tensor(masks, dtype=torch.float32, device=device)
            if masks.dim() == 1:
                masks = masks.unsqueeze(0)
            active = masks[:, PLANE_TO_INDEX[plane]] >= 0.5
            if active.sum().item() == 0:
                continue
            if active.sum().item() < imgs.size(0):
                imgs, labels = imgs[active], labels[active]

            optimizer.zero_grad()
            features = model.forward_features(imgs)
            logits = model.classifier(model.dropout(features))
            if logit_clamp > 0:
                logits = torch.clamp(logits, min=-logit_clamp, max=logit_clamp)

            l_ce = cls_loss_fn(logits, labels, pos_weight=pos_weight)
            total_loss = l_ce

            task_mask = (labels != -1).float()
            if not bool(task_mask.any()):
                continue
            if weight_decay > 0 and task_mask.sum() > 0:
                col_mask = (task_mask.sum(dim=0) > 0).float()
                l2 = (model.classifier.weight.pow(2).sum(dim=1) + model.classifier.bias.pow(2)) * col_mask
                total_loss = total_loss + 0.5 * weight_decay * l2.sum()

            batch_proto = 0.0
            if lambda_proto > 0 and global_protos:
                l_proto = fedproto_loss(features, labels, global_protos)
                total_loss = total_loss + lambda_proto * l_proto
                batch_proto = float(l_proto.item())
            if fedprox_mu > 0 and global_weight_ref is not None:
                total_loss = total_loss + fedprox_term(model, global_weight_ref, mu=fedprox_mu)
            if moon_loss_fn is not None and moon_weight > 0:
                with torch.no_grad():
                    z_global = global_ref_model.forward_features(imgs)
                    z_prev = prev_local_model.forward_features(imgs) if prev_local_model is not None else None
                total_loss = total_loss + moon_weight * moon_loss_fn(features, z_global, z_prev)

            total_loss.backward()

            loss_val = float(total_loss.item())
            bad = (not math.isfinite(loss_val) or abs(loss_val) > loss_cap
                   or not all(torch.isfinite(p.grad).all() if p.grad is not None else True for p in trainable))
            if bad:
                optimizer.zero_grad(set_to_none=True)
                consecutive_bad += 1
                skipped += 1
                if consecutive_bad >= 3:
                    optimizer.state.clear()
                continue
            consecutive_bad = 0
            total_ce += float(l_ce.item())
            total_proto += batch_proto
            n_ce += 1

            if aggregator_name == 'scaffold':
                _apply_scaffold_correction(model, scaffold_global_control, scaffold_client_control, frozen_masks)
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=grad_clip)
            optimizer.step()

            if not all(torch.isfinite(p.data).all() and float(p.data.abs().max().item()) <= weight_cap for p in trainable):
                if global_weight_ref is not None:
                    model.load_state_dict(global_weight_ref, strict=False)
                optimizer.state.clear()
                skipped += 1
                consecutive_bad += 1
                continue

            num_local_steps += 1
            last_loss = loss_val
            ep_sum += loss_val
            ep_n += 1
        epoch_means.append(ep_sum / max(ep_n, 1))

    mean_ce = total_ce / max(n_ce, 1)
    skip_fraction = skipped / max(num_local_steps + skipped, 1)
    unhealthy = (n_ce == 0 or not math.isfinite(mean_ce) or not math.isfinite(last_loss)
                 or abs(mean_ce) > 1e4 or abs(last_loss) > 1e4 or skip_fraction > 0.5)

    info: Dict[str, Any] = {
        'mean_ce': mean_ce,
        'mean_proto': total_proto / max(n_ce, 1),
        'num_local_steps': num_local_steps,
        'training_healthy': not unhealthy,
    }
    w_after = _snapshot_trainable(model)
    n_el = sum(v.numel() for v in w_before.values())
    drift_sq = sum(float((w_after[k].float() - v.float()).pow(2).sum()) for k, v in w_before.items() if k in w_after)
    drift_l2 = drift_sq ** 0.5
    drift_rms = drift_l2 / (n_el ** 0.5) if n_el > 0 else 0.0
    sd = [v for v in model.state_dict().values() if v.is_floating_point()]
    info['weight_drift_l2'] = drift_l2
    info['max_abs_weight'] = max((float(v.detach().abs().max()) for v in sd), default=0.0)
    info['weight_drift_rms_trainable'] = drift_rms
    info['max_abs_weight_trainable'] = max((float(v.abs().max()) for v in w_after.values()), default=0.0)
    if vlog:
        proto_str = f' proto={info["mean_proto"]:.4f}' if lambda_proto > 0 else ''
        skip_str = f' skipped={skipped}' if skipped else ''
        vlog.info(f'[R{round_id:>3d}] {short_cid}/{plane} local | loss/epoch=[{", ".join(f"{m:.4f}" for m in epoch_means)}] '
                  f'ce={mean_ce:.4f}{proto_str} steps={num_local_steps}{skip_str} drift_rms={drift_rms:.2e}')

    if aggregator_name == 'scaffold':
        new_ci, delta_ci = _update_client_control(
            scaffold_client_control, scaffold_global_control, w_before, w_after, parameter_lrs, num_local_steps, frozen_masks)
        info['new_client_control'] = new_ci
        info['delta_client_control'] = delta_ci
    return info
