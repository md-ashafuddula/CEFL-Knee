from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


def compute_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    labels = labels.astype(int)
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores, kind='mergesort')

    ranks = np.empty_like(order, dtype=np.float64)
    n = len(scores)
    i = 0
    sorted_scores = scores[order]
    while i < n:
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i:j + 1]] = avg_rank
        i = j + 1
    sum_pos_ranks = float(ranks[labels == 1].sum())
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

def compute_classification_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    labels = labels.astype(int)
    preds = (probs >= threshold).astype(int)
    tp = int(((preds == 1) & (labels == 1)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    n = len(labels)
    acc = float((preds == labels).mean()) if n > 0 else 0.0
    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    f1 = (2.0 * prec * sens / (prec + sens)) if (prec + sens) > 0 else 0.0
    return {
        'accuracy': acc,
        'sensitivity': sens,
        'specificity': spec,
        'precision': prec,
        'f1': float(f1),
        'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
    }


@torch.no_grad()
def format_auc(value: Optional[float]) -> str:
    return f'{value:.4f}' if value is not None else 'N/A(masked)'

@torch.no_grad()
def collect_logits_labels(model: nn.Module, loader, device: str = 'cpu') -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_all: List[np.ndarray] = []
    labels_all: List[np.ndarray] = []
    for imgs, labels, _mask, _meta in loader:
        logits = model(imgs.to(device))
        logits_all.append(logits.detach().cpu().numpy().reshape(logits.shape[0], -1))
        labels_all.append(labels.detach().cpu().numpy().reshape(labels.shape[0], -1))
    if not logits_all:
        return np.zeros((0, 1), dtype=np.float32), np.zeros((0, 1), dtype=np.int64)
    return np.concatenate(logits_all, axis=0), np.concatenate(labels_all, axis=0)

def binary_metrics_from_arrays(probs: np.ndarray, labels: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    probs = np.asarray(probs).reshape(-1)
    labels = np.asarray(labels).reshape(-1).astype(int)
    if probs.size == 0:
        return {'auc': 0.5, 'accuracy': 0.0, 'sensitivity': 0.0, 'specificity': 0.0,
                'precision': 0.0, 'f1': 0.0, 'n': 0, 'tp': 0, 'tn': 0, 'fp': 0, 'fn': 0}
    m = compute_classification_metrics(probs, labels, threshold=threshold)
    m['auc'] = compute_auc(probs, labels)
    m['n'] = int(labels.size)
    return m

def evaluate_plane_model_multitask(
    model: nn.Module,
    loader,
    tasks: Optional[List[str]] = None,
    device: str = 'cpu',
    threshold: float = 0.5,
) -> Dict[str, Dict[str, float]]:
    task_names = list(tasks) if tasks else ['acl', 'meniscus', 'abnormal']
    model.eval()
    probs: List[np.ndarray] = []
    labs: List[np.ndarray] = []
    for imgs, labels, _mask, _meta in loader:
        imgs = imgs.to(device)
        logits = model(imgs)
        probs.append(torch.sigmoid(logits).detach().cpu().numpy())
        labs.append(labels.detach().cpu().numpy())
    if not probs:
        masked_empty = {'auc': None, 'accuracy': None, 'sensitivity': None, 'specificity': None,
                         'precision': None, 'f1': None, 'n': 0, 'tp': 0, 'tn': 0, 'fp': 0, 'fn': 0,
                         'masked': True}
        out = {t: dict(masked_empty) for t in task_names}
        out['mean'] = dict(masked_empty)
        return out

    probs_arr = np.concatenate(probs, axis=0)
    labs_arr = np.concatenate(labs, axis=0).astype(int)
    return multitask_metrics_from_arrays(probs_arr, labs_arr, task_names, threshold=threshold)

def multitask_metrics_from_arrays(
    probs_arr: np.ndarray,
    labs_arr: np.ndarray,
    task_names: List[str],
    threshold: float = 0.5,
) -> Dict[str, Dict[str, Any]]:
    labs_arr = np.asarray(labs_arr).astype(int)

    out: Dict[str, Dict[str, Any]] = {}
    for i, task_name in enumerate(task_names):
        p_col_full = probs_arr[:, i]
        y_col_full = labs_arr[:, i]
        known_mask = y_col_full != -1
        p_col = p_col_full[known_mask]
        y_col = y_col_full[known_mask]

        if len(y_col) == 0 or len(set(y_col.tolist())) < 2:

            out[task_name] = {
                'auc': None, 'accuracy': None, 'sensitivity': None, 'specificity': None,
                'precision': None, 'f1': None, 'n': int(len(y_col)),
                'tp': 0, 'tn': 0, 'fp': 0, 'fn': 0, 'masked': True,
            }
            continue

        m = compute_classification_metrics(p_col, y_col, threshold=threshold)
        m['auc'] = compute_auc(p_col, y_col)
        m['n'] = int(len(y_col))
        m['masked'] = False
        out[task_name] = m

    unmasked_tasks = [t for t in task_names if not out[t].get('masked', False)]
    if not unmasked_tasks:
        mean_metrics: Dict[str, Any] = {
            'auc': None, 'accuracy': None, 'sensitivity': None, 'specificity': None,
            'precision': None, 'f1': None, 'n': 0, 'masked': True,
        }
    else:
        mean_metrics = {}
        numeric_keys = [k for k in out[unmasked_tasks[0]]
                        if k not in ('masked',) and isinstance(out[unmasked_tasks[0]][k], (int, float))]
        for key in numeric_keys:
            vals = [out[t][key] for t in unmasked_tasks if out[t].get(key) is not None]
            mean_metrics[key] = float(sum(vals) / len(vals)) if vals else None
        mean_metrics['masked'] = False
        mean_metrics['n_tasks_included'] = len(unmasked_tasks)
    out['mean'] = mean_metrics
    return out
