import os
from typing import List, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .partition import PLANES
from .mrnet_dataset import PLANE_TO_INDEX
from .preprocessing import (
    preprocess_rijeka_volume,
    normalize_intensity,
    MRNET_MEAN,
    MRNET_STD,
)

def _load_rijeka_mrnet_style_labels(
    rijeka_root: str,
    split: Optional[str],
) -> tuple[pd.DataFrame, str]:
    requested_split = split or "valid"

    if requested_split == "tune":
        csv_path = os.path.join(rijeka_root, "tune.csv")
        image_split = "train"
    elif requested_split in ("train", "valid"):
        csv_path = os.path.join(rijeka_root, f"{requested_split}.csv")
        image_split = requested_split
    else:
        raise ValueError(
            f"Unsupported Rijeka split={requested_split!r}; "
            "expected 'train', 'tune', or 'valid'."
        )

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Missing Rijeka split CSV: {csv_path}")

    df = pd.read_csv(
        csv_path,
        dtype=str,
        keep_default_na=False,
        na_filter=False,
    )

    if "image_no" in df.columns:
        df = df.rename(columns={"image_no": "case_id"})
    elif "case_id" not in df.columns:
        raise ValueError(
            f"{csv_path} must contain either 'image_no' or 'case_id'. "
            f"Found columns: {list(df.columns)}"
        )

    df["case_id"] = df["case_id"].astype(str).str.zfill(4)

    required = {"case_id", "acl", "abnormal", "meniscus"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"{csv_path} missing columns: {sorted(missing)}"
        )

    return df, image_split


def _find_rijeka_labels_multitask(
    rijeka_root: str, tasks: List[str], split: Optional[str],
    explicit_path: Optional[str] = None,
) -> pd.DataFrame:
    candidates = []
    if explicit_path:
        candidates.append(explicit_path)
    candidates += [
        os.path.join(rijeka_root, 'processed', 'rijeka_processed.csv'),
        os.path.join(rijeka_root, 'rijeka_processed.csv'),
        os.path.join(rijeka_root, 'labels.csv'),
    ] + [os.path.join(rijeka_root, f'{t}.csv') for t in tasks]
    if split is not None:
        for t in tasks:
            candidates += [
                os.path.join(rijeka_root, f'{split}-{t}.csv'),
                os.path.join(rijeka_root, f'{split}_{t}.csv'),
                os.path.join(rijeka_root, split, f'{t}.csv'),
            ]

    for path in candidates:
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        cols_lower = {c: c.strip().lower() for c in df.columns}
        df = df.rename(columns=cols_lower)
        if 'case_id' not in df.columns:
            for alt in ('id', 'case', 'examid', 'exam_id'):
                if alt in df.columns:
                    df = df.rename(columns={alt: 'case_id'})
                    break
            else:
                df.insert(0, 'case_id', df.iloc[:, 0].astype(str))
        df['case_id'] = df['case_id'].astype(str)

        out_cols = {'case_id': df['case_id']}
        found_any = False
        for task in tasks:
            label_col = None
            for cand in (task, f'{task}_binary', f'{task}_label',
                         f'{task}diagnosis', f'{task}binary'):
                if cand in df.columns:
                    label_col = cand
                    break
            if label_col is None and len(tasks) == 1 and df.shape[1] >= 2:

                label_col = [c for c in df.columns if c != 'case_id'][0]
            if label_col is not None:
                out_cols[task] = df[label_col].astype(int)
                found_any = True
            else:

                out_cols[task] = -1
        if not found_any:

            continue

        result = pd.DataFrame(out_cols)
        if split is not None and 'split' in df.columns:
            mask = df['split'].astype(str).str.lower() == str(split).lower()
            result = result[mask.values].reset_index(drop=True)
        return result[['case_id'] + tasks].reset_index(drop=True)

    raise FileNotFoundError(
        f'Could not find Rijeka labels for tasks={tasks}. Searched: {candidates}'
    )

def _find_volume_path(rijeka_root: str, plane: str, case_id: str, split: Optional[str]) -> Optional[str]:
    search: List[str] = []

    search += [
        os.path.join(rijeka_root, 'processed', plane, f'{case_id}.npy'),
        os.path.join(rijeka_root, 'processed', plane, f'{case_id}.pck'),
    ]
    if split is not None:
        search.append(os.path.join(rijeka_root, split, plane, f'{case_id}.npy'))
        search.append(os.path.join(rijeka_root, split, plane, f'{case_id}.pck'))
    search += [
        os.path.join(rijeka_root, plane, f'{case_id}.npy'),
        os.path.join(rijeka_root, plane.upper(), f'{case_id}.npy'),
        os.path.join(rijeka_root, f'{plane}_{case_id}.npy'),
    ]
    for p in search:
        if os.path.exists(p):
            return p
    return None

class RijekaPlaneDataset(Dataset):

    def __init__(
        self,
        rijeka_root: str,
        plane: str,
        task: str,
        split: Optional[str] = None,
        target_slices: int = 32,
        image_size: int = 256,
        normalize: bool = True,
        mean: float = MRNET_MEAN,
        std: float = MRNET_STD,
        multi_label: bool = False,
        tasks: Optional[List[str]] = None,
        rijeka_labels_csv: Optional[str] = None,
        case_id_filter: Optional[set] = None,
    ) -> None:
        super().__init__()
        assert plane in PLANES
        self.rijeka_root = rijeka_root
        self.rijeka_labels_csv = rijeka_labels_csv
        self.plane = plane
        self.task = task
        self.split = split
        self.case_id_filter = case_id_filter
        self.target_slices = int(target_slices)
        self.image_size = int(image_size)
        self.normalize = bool(normalize)
        self.mean = float(mean)
        self.std = float(std)
        self.multi_label = bool(multi_label)
        self.tasks = list(tasks) if tasks else ['acl', 'meniscus', 'abnormal']

        label_df, _image_split = _load_rijeka_mrnet_style_labels(
            rijeka_root=rijeka_root,
            split=split,
        )

        _mask_task_indices = [i for i, t in enumerate(self.tasks) if t != 'acl']

        self.entries: List[dict] = []
        for _, row in label_df.iterrows():
            case_id = str(row['case_id'])
            if self.case_id_filter is not None and case_id not in self.case_id_filter:
                continue
            path = _find_volume_path(
                rijeka_root,
                plane,
                case_id,
                split=_image_split,
            )
            if path is None:
                continue
            if self.multi_label:
                label_val = [int(row[t]) for t in self.tasks]
                for i in _mask_task_indices:
                    label_val[i] = -1
            else:

                label_val = int(row.get(task, 0))
            self.entries.append({
                'case_id': case_id,
                'label': label_val,
                'src_volume_path': path,
                'plane': plane,
                'kind': 'original',
            })

    @property
    def labels(self) -> np.ndarray:
        if self.multi_label:
            return np.array([e['label'] for e in self.entries], dtype=np.int64)
        return np.array([int(e['label']) for e in self.entries], dtype=np.int64)

    def __len__(self) -> int:
        return len(self.entries)

    def _load(self, path: str) -> np.ndarray:
        v = np.load(path)

        if v.dtype != np.uint8 and float(v.max()) <= 1.5:
            v = (v.astype(np.float32) * 255.0)
        if v.ndim != 3:
            raise ValueError(f'Expected 3D Rijeka volume, got shape {v.shape} at {path}')
        return preprocess_rijeka_volume(v, self.target_slices, self.image_size)

    def __getitem__(self, idx: int):
        entry = self.entries[idx]
        v = self._load(entry['src_volume_path'])
        if self.normalize:
            v = normalize_intensity(v, mean=self.mean, std=self.std)
        else:
            v = v.astype(np.float32) / 255.0
        tensor = torch.from_numpy(np.ascontiguousarray(v)).float().unsqueeze(0)
        if self.multi_label:
            label = torch.tensor(entry['label'], dtype=torch.float32)
        else:
            label = torch.tensor([float(entry['label'])], dtype=torch.float32)
        mask = torch.zeros(len(PLANES), dtype=torch.float32)
        mask[PLANE_TO_INDEX[self.plane]] = 1.0
        meta = {
            'case_id': entry['case_id'],
            'plane': self.plane,
            'kind': 'original',
            'client_id': 'rijeka',
        }
        return tensor, label, mask, meta

