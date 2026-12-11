from typing import Callable, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

def build_classification_loss(cfg: dict) -> Callable[..., torch.Tensor]:
    train_cfg = cfg.get('training', {}) or {}
    loss_name = str(train_cfg.get('loss', 'bce')).lower()
    gamma = float(train_cfg.get('focal_gamma', 2.0))

    if loss_name == 'focal':
        def _focal(logits, labels, pos_weight=None):
            mask = (labels != -1).float()
            y = labels.clamp(min=0.0)
            p = torch.sigmoid(logits)
            ce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight, reduction='none')
            p_t = p * y + (1 - p) * (1 - y)
            loss = ((1 - p_t).clamp(min=0.0) ** gamma) * ce
            if mask.sum() == 0:
                return torch.tensor(0.0, device=logits.device)
            return (loss * mask).sum() / mask.sum()
        return _focal

    def _bce(logits, labels, pos_weight=None):
        mask = (labels != -1).float()
        if bool((mask == 0).any()):
            per_elem = F.binary_cross_entropy_with_logits(
                logits, labels.clamp(min=0.0), pos_weight=pos_weight, reduction='none')
            if mask.sum() == 0:
                return torch.tensor(0.0, device=logits.device)
            return (per_elem * mask).sum() / mask.sum()
        return F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight)
    return _bce

def fedprox_term(model: nn.Module, global_weight_ref: Optional[Dict[str, torch.Tensor]], mu: float) -> torch.Tensor:
    device = next(model.parameters()).device
    prox = torch.tensor(0.0, device=device)
    if not global_weight_ref or mu <= 0:
        return prox
    for name, param in model.named_parameters():
        if not param.requires_grad or not param.is_floating_point():
            continue
        ref = global_weight_ref.get(name)
        if ref is not None:
            prox = prox + ((param - ref.to(device)) ** 2).sum()
    return (mu / 2.0) * prox

class MOONContrastiveLoss(nn.Module):
    def __init__(self, temperature: float = 0.5) -> None:
        super().__init__()
        self.temperature = float(temperature)

    def forward(self, z, z_global, z_prev):
        if z_global is None:
            return torch.tensor(0.0, device=z.device)
        z_n = F.normalize(z, dim=-1)
        pos = torch.exp(torch.sum(z_n * F.normalize(z_global, dim=-1), dim=-1) / self.temperature)
        if z_prev is not None:
            neg = torch.exp(torch.sum(z_n * F.normalize(z_prev, dim=-1), dim=-1) / self.temperature)
        else:
            neg = torch.zeros_like(pos)
        return -torch.log(pos / (pos + neg + 1e-8) + 1e-8).mean()

def proto_key(task_idx: int, label: int) -> int:
    return 2 * int(task_idx) + int(label)

def fedproto_loss(features: torch.Tensor, labels: torch.Tensor, protos: Optional[Dict[int, torch.Tensor]]) -> torch.Tensor:
    if not protos:
        return torch.tensor(0.0, device=features.device)
    terms = []
    for t in range(labels.size(1)):
        for lab in (0, 1):
            target = protos.get(proto_key(t, lab))
            if target is None:
                continue
            sel = labels[:, t] == lab
            if bool(sel.any()):
                terms.append(((features[sel] - target.to(features.device)) ** 2).mean(dim=1))
    if not terms:
        return torch.tensor(0.0, device=features.device)
    return torch.cat(terms).mean()
