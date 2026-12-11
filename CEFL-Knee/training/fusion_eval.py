from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.mrnet_fusion import MRNetLogisticFusion

@torch.no_grad()
def _collect_per_case_probs(
    plane_models: Dict[str, nn.Module],
    plane_loaders: Dict[str, DataLoader],
    tasks: List[str],
    device: str,
) -> Dict[str, Dict[str, List[float]]]:
    per_case: Dict[str, Dict[str, Any]] = {}
    for plane, model in plane_models.items():
        loader = plane_loaders.get(plane)
        if loader is None:
            continue
        model.eval().to(device)
        for imgs, labels, _mask, metas in loader:
            imgs = imgs.to(device)
            logits = model(imgs)
            probs = torch.sigmoid(logits).view(logits.size(0), -1).cpu().numpy()
            labs = labels.view(logits.size(0), -1).cpu().numpy()
            for bi, meta in enumerate(metas):
                cid = str(meta['case_id'])
                if cid not in per_case:
                    per_case[cid] = {'probs': {}, 'labels': labs[bi].tolist()}
                per_case[cid]['probs'][plane] = probs[bi].tolist()
    return per_case

def fit_and_evaluate_fusion(
    plane_models: Dict[str, nn.Module],
    tune_loaders: Dict[str, DataLoader],
    valid_loaders: Dict[str, DataLoader],
    tasks: List[str],
    device: str,
) -> Dict[str, Any]:
    tune_cases = _collect_per_case_probs(plane_models, tune_loaders, tasks, device)
    valid_cases = _collect_per_case_probs(plane_models, valid_loaders, tasks, device)

    out: Dict[str, Any] = {}
    all_aucs: List[float] = []

    for ti, task in enumerate(tasks):
        fusion = MRNetLogisticFusion()
        prob_cache: Dict[Tuple[str, ...], Tuple[np.ndarray, np.ndarray]] = {}
        for cid, entry in tune_cases.items():
            lbl = entry['labels'][ti]
            if lbl == -1:
                continue
            planes_present = fusion._subset_key(list(entry['probs'].keys()))
            if not planes_present:
                continue
            row = [entry['probs'][p][ti] for p in planes_present]
            prob_cache.setdefault(planes_present, ([], []))
            prob_cache[planes_present][0].append(row)
            prob_cache[planes_present][1].append(lbl)
        prob_cache_arr = {
            k: (np.array(v[0]), np.array(v[1], dtype=int))
            for k, v in prob_cache.items()
            if len(set(v[1])) >= 2
        }
        if prob_cache_arr:
            fusion.fit(prob_cache_arr)

        fused_probs, fused_labels = [], []
        for cid, entry in valid_cases.items():
            lbl = entry['labels'][ti]
            if lbl == -1:
                continue
            plane_probs_for_task = {p: v[ti] for p, v in entry['probs'].items()}
            fused_p, _used = fusion.predict_proba(plane_probs_for_task, list(entry['probs'].keys()))
            fused_probs.append(fused_p)
            fused_labels.append(lbl)

        if len(fused_labels) == 0 or len(set(fused_labels)) < 2:
            out[task] = {'auc': None, 'n': int(len(fused_labels)), 'masked': True}
            continue

        from training.evaluator import compute_auc, compute_classification_metrics
        p_arr, l_arr = np.array(fused_probs), np.array(fused_labels, dtype=int)
        m = compute_classification_metrics(p_arr, l_arr)
        m['auc'] = compute_auc(p_arr, l_arr)
        m['n'] = int(len(l_arr))
        out[task] = m
        all_aucs.append(m['auc'])

    out['mean'] = {
        'auc': (sum(all_aucs) / len(all_aucs)) if all_aucs else None,
        'n': sum(out[t].get('n', 0) for t in tasks),
    }
    return out
