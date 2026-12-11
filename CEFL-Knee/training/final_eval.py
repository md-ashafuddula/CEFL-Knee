import os
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import DataLoader

from data import MRNetPlaneDataset, mrnet_collate
from models import build_backbone
from training.evaluator import evaluate_plane_model_multitask, format_auc
from training.fusion_eval import fit_and_evaluate_fusion
from utils import aggregate_across_clients, find_latest_checkpoint, load_state_checked, log_across_client_summary

def resolve_checkpoint(cfg: dict, run_name: str, explicit: Optional[str] = None) -> str:
    if explicit:
        return explicit
    ckpt_root = cfg.get('paths', {}).get('checkpoint_dir', './results/checkpoints')
    run_dir = os.path.join(ckpt_root, run_name)
    metric = cfg.get('logging', {}).get('save_best_metric', 'auc')
    best = os.path.join(run_dir, f'best_{metric}.pt')
    if os.path.exists(best):
        return best
    latest = find_latest_checkpoint(run_dir)
    if latest:
        return latest
    raise FileNotFoundError(f'No checkpoint found under {run_dir}')

def build_per_client_models(cfg: dict, ckpt: Dict[str, Any], device: str) -> Dict[str, Dict[str, torch.nn.Module]]:
    model_cfg = dict(cfg.get('model', {}))
    model_cfg['num_tasks'] = len(cfg['experiment']['tasks'])
    states = ckpt.get('per_client_weights')
    if not states:
        raise RuntimeError('Checkpoint does not contain per-client weights.')
    out: Dict[str, Dict[str, torch.nn.Module]] = {}
    for cid, plane_states in states.items():
        out[cid] = {}
        for plane, state in plane_states.items():
            backbone = build_backbone(model_cfg).to(device)
            load_state_checked(backbone, state, context=f'{cid}/{plane}')
            out[cid][plane] = backbone.eval()
    return out

def eval_clients_per_plane(models_by_client, loaders: Dict[str, DataLoader], tasks: List[str], device: str, logger):
    out: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for cid, models in models_by_client.items():
        out[cid] = {}
        for plane, loader in loaders.items():
            if plane not in models:
                continue
            full = evaluate_plane_model_multitask(models[plane], loader, tasks=tasks, device=device)
            metrics = dict(full['mean'])
            metrics['per_task'] = {t: full[t] for t in tasks}
            out[cid][plane] = metrics
            per_task = ', '.join(f'{t}={format_auc(metrics["per_task"][t]["auc"])}' for t in tasks)
            logger.info(f'  {cid}/{plane}: mean AUC={format_auc(metrics["auc"])}  [{per_task}]  n={metrics["n"]}')
    return out

def plane_macro(per_client_per_plane, tasks: List[str]) -> Dict[str, Dict[str, Any]]:
    def stat(vals):
        vals = [v for v in vals if v is not None]
        if not vals:
            return {'auc_mean': None, 'auc_max': None, 'auc_min': None, 'n_clients': 0}
        return {'auc_mean': float(sum(vals) / len(vals)), 'auc_max': float(max(vals)),
                'auc_min': float(min(vals)), 'n_clients': len(vals)}
    out: Dict[str, Dict[str, Any]] = {}
    planes = sorted({p for d in per_client_per_plane.values() for p in d})
    for plane in planes:
        rows = [d[plane] for d in per_client_per_plane.values() if plane in d]
        entry = {'overall': stat([r['auc'] for r in rows])}
        for t in tasks:
            entry[t] = stat([r['per_task'][t]['auc'] for r in rows])
        out[plane] = entry
    return out

def client_wise_mean(per_client_per_plane, tasks: List[str], logger) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for cid, planes in per_client_per_plane.items():
        overall = [m['auc'] for m in planes.values() if m.get('auc') is not None]
        per_task = {}
        for t in tasks:
            vals = [m['per_task'][t]['auc'] for m in planes.values() if m['per_task'][t].get('auc') is not None]
            per_task[t] = float(sum(vals) / len(vals)) if vals else None
        out[cid] = {'mean_auc': float(sum(overall) / len(overall)) if overall else None,
                    'per_task_auc': per_task, 'n_planes': len(planes)}
        logger.info(f'{cid}: mean AUC={format_auc(out[cid]["mean_auc"])} across {len(planes)} plane(s)  '
                    f'[{", ".join(f"{t}={format_auc(per_task[t])}" for t in tasks)}]')
    return out

def fused_per_client(cfg: dict, models_by_client, eval_loaders: Dict[str, DataLoader], tasks: List[str],
                     device: str, logger, title: str, header: str, tag: str, skip_text: str, require_sagittal: bool = False):
    logger.info('')
    logger.info('-' * 60)
    logger.info(header)
    logger.info('-' * 60)
    paths, data_cfg = cfg['paths'], cfg.get('data', {})
    fused: Dict[str, Any] = {}
    for cid, models in models_by_client.items():
        planes = list(models.keys())
        if len(planes) < 2 or (require_sagittal and 'sagittal' not in planes):
            logger.info(f'  {cid}: {skip_text}')
            continue
        client_eval = {p: eval_loaders[p] for p in planes if p in eval_loaders}
        if not client_eval:
            continue
        tune_loaders = {}
        for plane in planes:
            ds = MRNetPlaneDataset(
                partition_dir=paths['partition_dir'], client_id=cid, plane=plane, split='tune',
                client_available_planes=planes,
                target_slices=int(data_cfg.get('mrnet_target_slices', 32)), image_size=int(data_cfg.get('image_size', 256)),
                multi_label=True, mrnet_root=paths['mrnet_root'], tasks=tasks,
            )
            tune_loaders[plane] = DataLoader(ds, batch_size=1, shuffle=False,
                                             num_workers=int(data_cfg.get('num_workers', 0)), collate_fn=mrnet_collate)
        res = fit_and_evaluate_fusion(models, tune_loaders, client_eval, tasks, device)
        per_task = ', '.join(f'{t}={format_auc(res.get(t, {}).get("auc"))}' for t in tasks)
        logger.info(f'  [{tag}, fused] {cid}: mean={format_auc(res["mean"].get("auc"))}  [{per_task}]')
        fused[cid] = res
    across = {}
    if fused:
        across = aggregate_across_clients(fused, tasks, auc_key='auc', mean_key='mean')
        logger.info('')
        log_across_client_summary(logger, f'{title} (fused) — across-client summary', across, tasks)
    return fused, across
