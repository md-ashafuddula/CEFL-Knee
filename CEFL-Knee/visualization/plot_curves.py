import os
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STRATEGY_COLORS: Dict[str, str] = {
    'fedavg':    '#1f77b4',
    'fedprox':   '#ff7f0e',
    'moon':      '#2ca02c',
    'scaffold':  '#d62728',
    'fedma':     '#9467bd',
    'prototype': '#8c564b',
    'local_only':   '#7f7f7f',
    'centralized':  '#17becf',
}
PLANE_COLORS: Dict[str, str] = {
    'axial':    '#1f77b4',
    'coronal':  '#ff7f0e',
    'sagittal': '#2ca02c',
}

def _ensure_dir(path: str) -> None:
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)

def _save_fig(fig, out_path: str, also_pdf: bool = False) -> None:
    _ensure_dir(out_path)
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    if also_pdf:
        base, _ = os.path.splitext(out_path)
        fig.savefig(base + '.pdf', bbox_inches='tight')
    plt.close(fig)

def _get_series(history: List[Dict[str, Any]], key: str) -> Tuple[List[int], List[float]]:
    xs: List[int] = []
    ys: List[float] = []
    for rec in history:
        if key in rec and rec[key] is not None:
            xs.append(int(rec.get('round', len(xs))))
            ys.append(float(rec[key]))
    return xs, ys

def plot_round_curve(
    history: List[Dict[str, Any]],
    out_path: str,
    metric_key: str = 'mean_auc',
    title: Optional[str] = None,
    ylabel: Optional[str] = None,
    color: Optional[str] = None,
    also_pdf: bool = False,
) -> Dict[str, Any]:
    xs, ys = _get_series(history, metric_key)
    if not xs:
        return {'status': 'empty', 'out_path': None}
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.plot(xs, ys, marker='o', linewidth=1.8, color=color or '#1f77b4')
    ax.set_xlabel('Federated round')
    ax.set_ylabel(ylabel or metric_key)
    ax.set_title(title or f'{metric_key} vs round')
    ax.grid(True, alpha=0.3)
    ax.set_xticks(xs)
    _save_fig(fig, out_path, also_pdf=also_pdf)
    return {'status': 'ok', 'out_path': out_path, 'n_points': len(xs)}

def plot_per_plane_curves(
    history: List[Dict[str, Any]],
    out_path: str,
    metric_key: str = 'auc',
    title: Optional[str] = None,
    also_pdf: bool = False,
) -> Dict[str, Any]:
    planes_seen: Dict[str, List[Tuple[int, float]]] = {}
    for rec in history:
        pp = rec.get('per_plane') or {}
        r = int(rec.get('round', 0))
        for plane, m in pp.items():
            if isinstance(m, dict) and metric_key in m:
                planes_seen.setdefault(plane, []).append((r, float(m[metric_key])))
    if not planes_seen:
        return {'status': 'empty', 'out_path': None}
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    for plane, pts in planes_seen.items():
        pts_sorted = sorted(pts, key=lambda t: t[0])
        xs = [p[0] for p in pts_sorted]
        ys = [p[1] for p in pts_sorted]
        ax.plot(
            xs, ys, marker='o', linewidth=1.8, label=plane,
            color=PLANE_COLORS.get(plane, None),
        )
    ax.set_xlabel('Federated round')
    ax.set_ylabel(f'per-plane {metric_key}')
    ax.set_title(title or f'Per-plane {metric_key} across rounds')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')
    _save_fig(fig, out_path, also_pdf=also_pdf)
    return {'status': 'ok', 'out_path': out_path, 'planes': sorted(planes_seen.keys())}
