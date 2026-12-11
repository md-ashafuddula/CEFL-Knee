import json
import os
from typing import Any, Dict, List

import pandas as pd

from .partition import (
    PLANES,
    load_mrnet_labels,
    mrnet_volume_path,
    split_train_tune,
)

def _build_entries(
    root: str,
    split: str,
    case_ids: List[str],
    labels: pd.DataFrame,
    planes: List[str],
    task: str,
    source: str,
) -> Dict[str, List[dict]]:
    label_rows = labels.set_index(labels['case_id'].astype(str))
    plane_entries: Dict[str, List[dict]] = {p: [] for p in planes}
    for cid in case_ids:
        if cid not in label_rows.index:
            continue
        row = label_rows.loc[cid]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        label_val = int(row.get('acl', 0)) if task == 'all' else int(row.get(task, 0))
        for plane in planes:
            path = mrnet_volume_path(root, split, plane, cid)
            if not os.path.exists(path):
                continue
            plane_entries[plane].append({
                'case_id': cid,
                'label': label_val,
                'src_volume_path': path,
                'plane': plane,
                'kind': 'original',
                'source': source,
            })
    return plane_entries

def _write_client_manifests(
    partition_dir: str,
    client_id: str,
    plane_entries: Dict[str, List[dict]],
    train_ids: set,
    tune_ids: set,
) -> Dict[str, Dict[str, int]]:
    counts: Dict[str, Dict[str, int]] = {}
    for plane, entries in plane_entries.items():
        if not entries:
            counts[plane] = {'train': 0, 'tune': 0}
            continue
        plane_dir = os.path.join(partition_dir, client_id, plane)
        os.makedirs(plane_dir, exist_ok=True)
        train_entries = [e for e in entries if e['case_id'] in train_ids]
        tune_entries  = [e for e in entries if e['case_id'] in tune_ids]
        for split_name, ents in (('train', train_entries), ('tune', tune_entries)):
            with open(os.path.join(plane_dir, f'{split_name}_manifest.json'), 'w') as f:
                json.dump(ents, f, indent=2)
        counts[plane] = {'train': len(train_entries), 'tune': len(tune_entries)}
    return counts

def partition_med_split_mrnet_rijeka(
    mrnet_root: str,
    rijeka_root: str,
    partition_dir: str,
    use_synthetic_planes_for_rijeka: bool,
    seed: int,
    task: str = 'acl',
    train_tune_ratio: float = 0.85,
    target_slices: int = 32,
    image_size: int = 256,
) -> Dict[str, Any]:
    os.makedirs(partition_dir, exist_ok=True)

    print('[med_split] building client_0 (MRNet, all planes)')
    mrnet_labels = load_mrnet_labels(mrnet_root, split='train')
    mrnet_ids = mrnet_labels['case_id'].astype(str).tolist()
    mrnet_train_ids, mrnet_tune_ids = split_train_tune(
        mrnet_ids, train_ratio=train_tune_ratio, seed=seed,
    )
    mrnet_planes = list(PLANES)
    mrnet_entries = _build_entries(
        mrnet_root, 'train', mrnet_ids, mrnet_labels, mrnet_planes, task, 'mrnet',
    )
    c0_counts = _write_client_manifests(
        partition_dir, 'client_0', mrnet_entries,
        set(mrnet_train_ids), set(mrnet_tune_ids),
    )

    rijeka_planes = list(PLANES) if use_synthetic_planes_for_rijeka else ['sagittal']
    print(f'[med_split] building client_1 (Rijeka, planes={rijeka_planes})')
    rijeka_labels = load_mrnet_labels(rijeka_root, split='train')
    rijeka_ids = rijeka_labels['case_id'].astype(str).tolist()
    rijeka_train_ids, rijeka_tune_ids = split_train_tune(
        rijeka_ids, train_ratio=train_tune_ratio, seed=seed + 1,
    )
    rijeka_entries = _build_entries(
        rijeka_root, 'train', rijeka_ids, rijeka_labels, rijeka_planes, task, 'rijeka',
    )
    c1_counts = _write_client_manifests(
        partition_dir, 'client_1', rijeka_entries,
        set(rijeka_train_ids), set(rijeka_tune_ids),
    )

    summary = {
        'client_0': {
            'source': 'mrnet',
            'scanner': 'GE',
            'planes': mrnet_planes,
            'plane_counts': c0_counts,
            'total_cases': len(mrnet_ids),
        },
        'client_1': {
            'source': 'rijeka',
            'scanner': 'Siemens Avanto 1.5T',
            'planes': rijeka_planes,
            'plane_counts': c1_counts,
            'total_cases': len(rijeka_ids),
            'use_synthetic_planes': use_synthetic_planes_for_rijeka,
            'note': (
                'All three planes available (sagittal=real, axial/coronal=synthesized). '
                'Using all three.' if use_synthetic_planes_for_rijeka else
                'Sagittal only (real acquisition) — preserves scanner+plane heterogeneity.'
            ),
        },
        'task': task,
        'heterogeneity_axes': ['scanner', 'plane' if not use_synthetic_planes_for_rijeka else 'scanner_only'],
    }
    with open(os.path.join(partition_dir, 'med_split_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'[med_split] done. summary → {partition_dir}/med_split_summary.json')
    print(f'  client_0 (MRNet):  {len(mrnet_ids)} cases, planes={mrnet_planes}')
    print(f'  client_1 (Rijeka): {len(rijeka_ids)} cases, planes={rijeka_planes}')
    return summary
