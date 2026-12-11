import argparse
import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from data import MRNetGlobalValidDataset, RijekaPlaneDataset, mrnet_collate
from models import build_backbone
from training.evaluator import compute_auc
from utils import load_checkpoint, load_state_checked
from utils.naming import normalize_design, DESIGN_LABEL, run_name

PLANE = 'sagittal'

@dataclass
class Run:
    design: str
    name: str
    path: str
    ckpt: Dict[str, Any]

    @property
    def cfg(self) -> dict:
        return self.ckpt['cfg']

    @property
    def tasks(self) -> List[str]:
        return list(self.cfg['experiment']['tasks'])

def add_run_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument('--ckpt-root', required=True, help='directory holding one folder per run name')
    ap.add_argument('--split', required=True)
    ap.add_argument('--agg', default='fedavg')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--designs', nargs='+', default=list(DESIGN_LABEL), type=normalize_design, choices=list(DESIGN_LABEL))
    ap.add_argument('--which', default='best_auc.pt', help='checkpoint file inside each run folder')
    ap.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--out-dir', default='analysis_out')

def load_runs(args) -> List[Run]:
    runs = []
    for design in args.designs:
        name = run_name(args.split, design, args.agg, args.seed)
        path = os.path.join(args.ckpt_root, name, args.which)
        runs.append(Run(design, name, path, load_checkpoint(path, map_location='cpu')))
    return runs

def model_cfg(run: Run, design: str = None, pretrained: bool = False) -> dict:
    cfg = dict(run.cfg['model'])
    cfg['num_tasks'] = len(run.tasks)
    cfg['pretrained'] = pretrained
    if design is not None:
        cfg['design'] = design
    return cfg

def client_plane_state(run: Run, plane: str = PLANE, client: str = None) -> Dict[str, torch.Tensor]:
    weights = run.ckpt['per_client_weights']
    for cid in sorted(weights):
        if (client is None or cid == client) and plane in weights[cid]:
            return weights[cid][plane]
    raise KeyError(f'no {plane} weights in {run.path}')

def build_model(run: Run, device: str, plane: str = PLANE) -> torch.nn.Module:
    model = build_backbone(model_cfg(run)).to(device)
    load_state_checked(model, client_plane_state(run, plane), context=f'{run.name}/{plane}')
    return model.eval()

def pretrained_model(run: Run, device: str) -> torch.nn.Module:
    pretrained = bool(run.cfg['model'].get('pretrained', True))
    return build_backbone(model_cfg(run, design='ffl_knee', pretrained=pretrained)).to(device).eval()

def _loader(ds, cfg: dict) -> DataLoader:
    return DataLoader(ds, batch_size=1, shuffle=False, num_workers=int(cfg.get('data', {}).get('num_workers', 0)),
                      collate_fn=mrnet_collate)

def mrnet_valid_loader(run: Run, plane: str = PLANE) -> DataLoader:
    cfg = run.cfg
    d = cfg.get('data', {})
    ds = MRNetGlobalValidDataset(
        mrnet_root=cfg['paths']['mrnet_root'], plane=plane, task=cfg['experiment'].get('task', 'acl'),
        target_slices=int(d.get('mrnet_target_slices', 32)), image_size=int(d.get('image_size', 256)),
        multi_label=True, tasks=run.tasks)
    return _loader(ds, cfg)

def rijeka_loader(run: Run) -> DataLoader:
    cfg = run.cfg
    d = cfg.get('data', {})
    ds = RijekaPlaneDataset(
        rijeka_root=cfg['paths']['rijeka_root'], plane=PLANE, task=cfg['experiment'].get('task', 'acl'), split='valid',
        target_slices=int(d.get('rijeka_target_slices', 32)), image_size=int(d.get('image_size', 256)),
        multi_label=True, tasks=run.tasks)
    return _loader(ds, cfg)

@torch.no_grad()
def predict(model: torch.nn.Module, loader: DataLoader, device: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    logits, labels, feats = [], [], []
    for imgs, lab, _mask, _meta in loader:
        f = model.forward_features(imgs.to(device))
        logits.append(model.classifier(f).cpu().numpy())
        feats.append(f.cpu().numpy())
        labels.append(lab.numpy().reshape(lab.shape[0], -1))
    return np.concatenate(logits), np.concatenate(labels), np.concatenate(feats)

def task_arrays(logits: np.ndarray, labels: np.ndarray, tasks: List[str], task: str = 'acl') -> Tuple[np.ndarray, np.ndarray]:
    i = tasks.index(task)
    keep = labels[:, i] != -1
    return logits[keep, i], labels[keep, i].astype(int)

def task_auc(logits: np.ndarray, labels: np.ndarray, tasks: List[str], task: str = 'acl') -> float:
    s, y = task_arrays(logits, labels, tasks, task)
    return compute_auc(s, y)
