import os
import json
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

PLANES = ('axial', 'coronal', 'sagittal')
TASKS = ('abnormal', 'acl', 'meniscus')

def load_mrnet_labels(mrnet_root: str, split: str) -> pd.DataFrame:
    assert split in ('train', 'tune', 'valid')
    frames = []
    for task in TASKS:
        csv_path = os.path.join(mrnet_root, f'{split}-{task}.csv')
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f'Missing MRNet label file: {csv_path}')

        with open(csv_path) as f:
            first = f.readline().strip()
        first_cell = first.split(',')[0] if first else ''

        has_header = not first_cell.lstrip('-').isdigit()
        if has_header:
            df = pd.read_csv(csv_path)

            cols = [c.strip().lower() for c in df.columns]
            df.columns = cols

            id_col = next((c for c in cols if c in ('case_id', 'id', 'case')), cols[0])
            lbl_col = next((c for c in cols if c == task), None)
            if lbl_col is None:

                lbl_col = [c for c in cols if c != id_col][0]
            df = df.rename(columns={id_col: 'case_id', lbl_col: task})
            df = df[['case_id', task]]
        else:
            df = pd.read_csv(csv_path, header=None, names=['case_id', task])
        df['case_id'] = df['case_id'].astype(str).str.zfill(4)
        df[task] = df[task].astype(int)
        frames.append(df.set_index('case_id'))
    out = pd.concat(frames, axis=1)
    out = out.reset_index()
    return out

def load_mrnet_labels_merged(root: str) -> pd.DataFrame:
    frames = [load_mrnet_labels(root, 'train')]
    try:
        frames.append(load_mrnet_labels(root, 'tune'))
    except (FileNotFoundError, AssertionError):
        pass
    merged = pd.concat(frames, ignore_index=True)
    merged = merged.drop_duplicates(subset='case_id', keep='first').reset_index(drop=True)
    return merged

def mrnet_volume_path(mrnet_root: str, split: str, plane: str, case_id: str) -> str:
    return os.path.join(mrnet_root, split, plane, f'{case_id}.npy')

def _iid_partition(case_ids: List[str], num_clients: int, rng: np.random.Generator) -> List[List[str]]:
    ids = list(case_ids)
    rng.shuffle(ids)
    return [ids[i::num_clients] for i in range(num_clients)]

def _non_iid_partition(
    case_ids: List[str],
    labels: pd.DataFrame,
    task: str,
    num_clients: int,
    rng: np.random.Generator,
    alpha: float = 0.5,
    min_per_client: int = 1,
    min_pos_per_client: int = 5,
    min_neg_per_client: int = 5,
    max_resamples: int = 200,
) -> List[List[str]]:
    case_ids = list(case_ids)
    label_map = dict(zip(labels['case_id'].astype(str), labels[task].astype(int)))
    pos = [cid for cid in case_ids if label_map.get(cid, 0) == 1]
    neg = [cid for cid in case_ids if label_map.get(cid, 0) == 0]
    n_pos, n_neg = len(pos), len(neg)

    max_feasible_pos = max(1, n_pos // (2 * num_clients))
    max_feasible_neg = max(1, n_neg // (2 * num_clients))
    eff_min_pos = min(min_pos_per_client, max_feasible_pos)
    eff_min_neg = min(min_neg_per_client, max_feasible_neg)
    if eff_min_pos < min_pos_per_client or eff_min_neg < min_neg_per_client:
        print(
            f'[partition] Relaxing class floor: requested '
            f'min_pos={min_pos_per_client}/min_neg={min_neg_per_client}, '
            f'using min_pos={eff_min_pos}/min_neg={eff_min_neg} '
            f'(n_pos={n_pos}, n_neg={n_neg}, num_clients={num_clients})'
        )

    def _split_with_dirichlet(items: List[str]) -> List[List[str]]:
        if len(items) == 0:
            return [[] for _ in range(num_clients)]
        proportions = rng.dirichlet([alpha] * num_clients)
        counts = (proportions * len(items)).astype(int)
        counts[-1] = len(items) - counts[:-1].sum()
        buckets, start = [], 0
        for c in counts:
            buckets.append(items[start:start + int(c)])
            start += int(c)
        return buckets

    def _draw_once() -> Tuple[List[List[str]], List[List[str]]]:
        local_pos, local_neg = list(pos), list(neg)
        rng.shuffle(local_pos)
        rng.shuffle(local_neg)
        return _split_with_dirichlet(local_pos), _split_with_dirichlet(local_neg)

    accepted = False
    pos_buckets: List[List[str]] = []
    neg_buckets: List[List[str]] = []
    for attempt in range(max_resamples):
        pos_buckets, neg_buckets = _draw_once()
        ok = all(
            len(pos_buckets[i]) >= eff_min_pos and len(neg_buckets[i]) >= eff_min_neg
            for i in range(num_clients)
        )
        if ok:
            accepted = True
            if attempt > 0:
                print(f'[partition] Dirichlet draw accepted after {attempt + 1} attempts')
            break

    if not accepted:

        print(
            f'[partition] Could not satisfy class floor with Dirichlet(alpha={alpha}) '
            f'after {max_resamples} attempts. Donating samples from richest clients.'
        )
        for cls_buckets, floor in ((pos_buckets, eff_min_pos), (neg_buckets, eff_min_neg)):
            for i in range(num_clients):
                while len(cls_buckets[i]) < floor:
                    donor = max(range(num_clients), key=lambda k: len(cls_buckets[k]))
                    if donor == i or len(cls_buckets[donor]) <= floor:
                        break
                    cls_buckets[i].append(cls_buckets[donor].pop())

    client_cases: List[List[str]] = []
    for i in range(num_clients):
        merged = pos_buckets[i] + neg_buckets[i]
        rng.shuffle(merged)
        client_cases.append(merged)

    print('[partition] non-IID class distribution per client:')
    for i in range(num_clients):
        p = len(pos_buckets[i])
        n = len(neg_buckets[i])
        rate = p / max(p + n, 1)
        print(f'  client_{i}: {p + n} cases ({p} pos, {n} neg, pos_rate={rate:.2f})')

    for i, cases in enumerate(client_cases):
        client_pos = sum(1 for cid in cases if label_map.get(cid, 0) == 1)
        client_neg = len(cases) - client_pos
        if client_pos == 0 or client_neg == 0:
            raise ValueError(
                f'Partition produced a degenerate client_{i}: '
                f'pos={client_pos}, neg={client_neg}. '
                f'This client cannot train a binary classifier. '
                f'Increase num_clients, increase dirichlet_alpha, or check '
                f'min_pos_per_client/min_neg_per_client floors.'
            )

    return client_cases

def partition_mrnet_cases(
    mrnet_root: str,
    num_clients: int,
    task: str,
    strategy: str,
    seed: int,
    dirichlet_alpha: float = 1.0,
) -> Tuple[List[List[str]], pd.DataFrame]:
    labels = load_mrnet_labels(mrnet_root, split='train')
    case_ids = labels['case_id'].astype(str).tolist()
    rng = np.random.default_rng(seed)
    if strategy == 'iid':
        clients = _iid_partition(case_ids, num_clients, rng)
    elif strategy == 'non_iid':
        clients = _non_iid_partition(case_ids, labels, task, num_clients, rng, alpha=dirichlet_alpha)
    else:
        raise ValueError(f'Unknown split strategy: {strategy}')
    return clients, labels

def split_train_tune(
    case_ids: List[str],
    train_ratio: float,
    seed: int,
) -> Tuple[List[str], List[str]]:
    rng = np.random.default_rng(seed)
    ids = list(case_ids)
    rng.shuffle(ids)
    n_train = int(round(train_ratio * len(ids)))
    return ids[:n_train], ids[n_train:]

def _label_for_task(row: pd.Series, task: str) -> int:
    if task == 'all':

        return int(row.get('acl', 0))
    return int(row.get(task, 0))

def build_manifests(
    partition_dir: str,
    mrnet_root: str,
    client_plane_config: Dict[str, List[str]],
    client_cases: List[List[str]],
    labels: pd.DataFrame,
    task: str,
    train_tune_ratio: float,
    seed: int,
) -> Dict[str, Dict[str, Dict[str, List[dict]]]]:
    os.makedirs(partition_dir, exist_ok=True)
    label_rows = labels.set_index(labels['case_id'].astype(str))
    manifests: Dict[str, Dict[str, Dict[str, List[dict]]]] = {}

    client_ids = sorted(client_plane_config.keys(), key=lambda s: int(s.split('_')[-1]))
    assert len(client_cases) == len(client_ids), (
        f'Number of case buckets ({len(client_cases)}) != number of clients '
        f'({len(client_ids)})'
    )

    for idx, cid in enumerate(client_ids):
        planes = list(client_plane_config[cid])
        cases = client_cases[idx]
        train_cases, tune_cases = split_train_tune(
            cases, train_ratio=train_tune_ratio, seed=seed + 17 * idx
        )
        manifests[cid] = {}
        client_dir = os.path.join(partition_dir, cid)
        os.makedirs(client_dir, exist_ok=True)
        for plane in planes:
            plane_dir = os.path.join(client_dir, plane)
            os.makedirs(plane_dir, exist_ok=True)
            manifests[cid][plane] = {'train': [], 'tune': []}
            for split_name, cases_for_split in (('train', train_cases), ('tune', tune_cases)):
                for case_id in cases_for_split:
                    if case_id not in label_rows.index:
                        continue
                    row = label_rows.loc[case_id]
                    if isinstance(row, pd.DataFrame):
                        row = row.iloc[0]
                    entry = {
                        'case_id': case_id,
                        'label': _label_for_task(row, task),
                        'src_volume_path': mrnet_volume_path(mrnet_root, 'train', plane, case_id),
                        'plane': plane,
                        'kind': 'original',
                    }
                    manifests[cid][plane][split_name].append(entry)
            for split_name in ('train', 'tune'):
                mpath = os.path.join(plane_dir, f'{split_name}_manifest.json')
                with open(mpath, 'w') as f:
                    json.dump(manifests[cid][plane][split_name], f, indent=2)

    summary = {
        cid: {
            p: {
                'train': len(manifests[cid][p]['train']),
                'tune': len(manifests[cid][p]['tune']),
            }
            for p in manifests[cid]
        }
        for cid in manifests
    }
    with open(os.path.join(partition_dir, 'partition_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    return manifests

def load_manifest(
    partition_dir: str,
    client_id: str,
    plane: str,
    split: str,
) -> List[dict]:
    mpath = os.path.join(partition_dir, client_id, plane, f'{split}_manifest.json')
    if not os.path.exists(mpath):
        return []
    with open(mpath) as f:
        return json.load(f)


def _client_sources_from_manifests(partition_dir: str, client_id: str) -> set:
    client_dir = os.path.join(partition_dir, client_id)
    sources: set = set()
    if not os.path.isdir(client_dir):
        return sources
    for plane in os.listdir(client_dir):
        pdir = os.path.join(client_dir, plane)
        if not os.path.isdir(pdir):
            continue
        for split in ('train', 'tune'):
            for e in load_manifest(partition_dir, client_id, plane, split):
                
                if e.get('source'):
                    sources.add(str(e['source']).lower())
    return sources

def detect_client_data_sources(partition_dir: str, client_ids: List[str]) -> Dict[str, str]:
    candidates = [
        os.path.join(partition_dir, 'med_split_summary.json'),
        os.path.join(partition_dir, 'partition_summary.json'),
    ]
    summary = None
    for path in candidates:
        if os.path.exists(path):
            with open(path) as f:
                summary = json.load(f)
            break

    out: Dict[str, str] = {}
    for cid in client_ids:
        srcs = _client_sources_from_manifests(partition_dir, cid)
        if len(srcs) > 1:
            out[cid] = 'mixed'
        elif len(srcs) == 1:
            out[cid] = next(iter(srcs))
        elif summary:
            out[cid] = str(summary.get(cid, {}).get('source', 'mrnet')).lower()
        else:
            out[cid] = 'mrnet'
    return out

def build_source_aware_multilabel_lookup(
    tasks: List[str],
    mrnet_root: Optional[str],
    rijeka_root: Optional[str] = None,
) -> Dict[tuple, List[int]]:
    out: Dict[tuple, List[int]] = {}
    if mrnet_root:
        df = load_mrnet_labels_merged(mrnet_root)
        for _, row in df.iterrows():
            out[('mrnet', str(row['case_id']))] = [int(row[t]) for t in tasks]
    if rijeka_root:
        df = load_mrnet_labels_merged(rijeka_root)
        mask_idx = [i for i, t in enumerate(tasks) if t != 'acl']
        for _, row in df.iterrows():
            vec = [int(row[t]) for t in tasks]
            for i in mask_idx:
                vec[i] = -1
            out[('rijeka', str(row['case_id']))] = vec
    return out


def build_per_client_multilabel_lookups(
    client_source: Dict[str, str],
    tasks: List[str],
    mrnet_root: Optional[str],
    rijeka_root: Optional[str],
) -> Dict[str, Dict[str, List[int]]]:
    out: Dict[str, Dict[str, List[int]]] = {}
    mrnet_lookup_cache: Optional[Dict[str, List[int]]] = None
    rijeka_lookup_cache: Optional[Dict[str, List[int]]] = None
    source_aware_cache: Optional[Dict[tuple, List[int]]] = None
    mask_task_indices = [i for i, t in enumerate(tasks) if t != 'acl']

    for cid, source in client_source.items():
        if source == 'mixed':

            if source_aware_cache is None:
                source_aware_cache = build_source_aware_multilabel_lookup(
                    tasks, mrnet_root, rijeka_root)
            out[cid] = source_aware_cache
        elif source == 'rijeka':
            if rijeka_lookup_cache is None:
                if not rijeka_root:
                    raise ValueError(
                        f'Client {cid} is Rijeka-sourced per the partition summary, but '
                        f'paths.rijeka_root is not set in the config.'
                    )
                label_df = load_mrnet_labels_merged(rijeka_root)
                rijeka_lookup_cache = {}
                for _, row in label_df.iterrows():
                    vec = [int(row[t]) for t in tasks]
                    for i in mask_task_indices:
                        vec[i] = -1
                    rijeka_lookup_cache[str(row['case_id'])] = vec
            out[cid] = rijeka_lookup_cache
        else:
            if mrnet_lookup_cache is None:
                if not mrnet_root:
                    raise ValueError(f'Client {cid} is MRNet-sourced, but paths.mrnet_root is not set.')
                label_df = load_mrnet_labels_merged(mrnet_root)
                mrnet_lookup_cache = {
                    str(row['case_id']): [int(row[t]) for t in tasks]
                    for _, row in label_df.iterrows()
                }
            out[cid] = mrnet_lookup_cache
    return out
