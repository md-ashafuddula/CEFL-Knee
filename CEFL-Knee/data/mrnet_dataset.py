import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .partition import PLANES, load_manifest
from .preprocessing import (
    preprocess_mrnet_volume,
    preprocess_rijeka_volume,
    normalize_intensity,
    MRNET_MEAN,
    MRNET_STD,
)

PLANE_TO_INDEX: Dict[str, int] = {p: i for i, p in enumerate(PLANES)}

def build_plane_mask(
    sample_plane: str,
    client_available_planes: List[str],
) -> torch.Tensor:
    mask = torch.zeros(len(PLANES), dtype=torch.float32)
    if sample_plane in client_available_planes and sample_plane in PLANE_TO_INDEX:
        mask[PLANE_TO_INDEX[sample_plane]] = 1.0
    return mask

class MRNetPlaneDataset(Dataset):

    def __init__(
        self,
        partition_dir: str,
        client_id: str,
        plane: str,
        split: str,
        client_available_planes: List[str],
        target_slices: int = 32,
        image_size: int = 256,
        normalize: bool = True,
        mean: float = MRNET_MEAN,
        std: float = MRNET_STD,
        manifest_override: Optional[List[dict]] = None,
        multi_label: bool = False,
        mrnet_root: Optional[str] = None,
        tasks: Optional[List[str]] = None,
        multitask_label_lookup: Optional[Dict[str, List[int]]] = None,
        source_override: Optional[str] = None,
    ) -> None:
        super().__init__()
        assert plane in PLANES
        assert split in ('train', 'tune')
        self.partition_dir = partition_dir
        self.client_id = client_id
        self.plane = plane
        self.split = split
        self.client_available_planes = list(client_available_planes)
        self.target_slices = int(target_slices)
        self.image_size = int(image_size)
        self.normalize = bool(normalize)
        self.mean = float(mean)
        self.std = float(std)

        if manifest_override is not None:
            self.manifest = list(manifest_override)
        else:
            self.manifest = load_manifest(partition_dir, client_id, plane, split)

        if source_override is not None:
            self.manifest = [dict(e, source=e.get('source') or source_override) for e in self.manifest]
        self._plane_mask = build_plane_mask(plane, self.client_available_planes)

        self.multi_label = bool(multi_label)
        self.tasks = list(tasks) if tasks else ['abnormal', 'acl', 'meniscus']
        self._multi_labels: Dict[str, List[int]] = {}
        if self.multi_label:
            if multitask_label_lookup is not None:

                self._multi_labels = dict(multitask_label_lookup)
            elif mrnet_root is None:
                raise ValueError('MRNetPlaneDataset(multi_label=True) requires either '
                                  'mrnet_root or multitask_label_lookup.')
            else:
                from .partition import load_mrnet_labels_merged
                label_df = load_mrnet_labels_merged(mrnet_root)
                for _, row in label_df.iterrows():
                    cid = str(row['case_id'])
                    self._multi_labels[cid] = [int(row[t]) for t in self.tasks]

    def _label_vec(self, entry: dict):
        cid = str(entry['case_id'])
        src = str(entry.get('source', 'mrnet')).lower()
        vec = self._multi_labels.get((src, cid))
        if vec is None:
            vec = self._multi_labels.get(cid)
        return vec

    @property
    def labels(self) -> np.ndarray:
        if self.multi_label:
            return np.array(
                [self._label_vec(e) for e in self.manifest],
                dtype=np.int64,
            )
        return np.array([int(e['label']) for e in self.manifest], dtype=np.int64)

    def class_counts(self) -> Tuple[int, int]:
        y = self.labels
        return int((y == 0).sum()), int((y == 1).sum())

    def _resolve_path(self, entry: dict) -> str:
        if entry.get('kind', 'original') == 'original':
            return entry['src_volume_path']
        local = entry.get('local_path')
        if local is None:

            fname = entry.get('filename')
            if fname is None:
                raise KeyError(f'Manifest entry missing local_path/filename: {entry}')
            local = os.path.join(self.partition_dir, self.client_id, self.plane, fname)
        return local

    def _load_volume(self, path: str, source: str = "mrnet") -> np.ndarray:
        v = np.load(path)

        if v.dtype != np.uint8 and float(v.max()) <= 1.5:
            v = (v.astype(np.float32) * 255.0)
        if v.ndim != 3:
            raise ValueError(f'Expected 3D volume, got shape {v.shape} for {path}')
        if source == 'rijeka':
            v = preprocess_rijeka_volume(v, target_slices=self.target_slices, image_size=self.image_size)
        else:
            v = preprocess_mrnet_volume(v, target_slices=self.target_slices, image_size=self.image_size)
        return v

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        entry = self.manifest[idx]
        path = self._resolve_path(entry)
        v = self._load_volume(path, source=str(entry.get('source', 'mrnet')).lower())
        if self.normalize:
            v = normalize_intensity(v, mean=self.mean, std=self.std)
        else:
            v = v.astype(np.float32) / 255.0
        tensor = torch.from_numpy(np.ascontiguousarray(v)).float().unsqueeze(0)
        if self.multi_label:
            cid = str(entry['case_id'])
            vec = self._label_vec(entry)
            if vec is None:
                raise KeyError(
                    f"case_id {cid} (source={entry.get('source', 'mrnet')}) not found in "
                    f"multi-task label lookup -- was mrnet_root/rijeka_root the same root "
                    f"this partition was built from?"
                )
            label = torch.tensor(vec, dtype=torch.float32)
        else:
            label = torch.tensor([float(entry['label'])], dtype=torch.float32)
        meta = {
            'case_id': entry['case_id'],
            'plane': self.plane,
            'kind': entry.get('kind', 'original'),
            'client_id': self.client_id,
        }
        return tensor, label, self._plane_mask, meta

class MRNetGlobalValidDataset(Dataset):

    def __init__(
        self,
        mrnet_root: str,
        plane: str,
        task: str,
        target_slices: int = 32,
        image_size: int = 256,
        normalize: bool = True,
        mean: float = MRNET_MEAN,
        std: float = MRNET_STD,
        multi_label: bool = False,
        tasks: Optional[List[str]] = None,
        force_mask_tasks: Optional[List[str]] = None,
        is_rijeka: bool = False,
    ) -> None:
        super().__init__()
        assert plane in PLANES
        from .partition import load_mrnet_labels, mrnet_volume_path
        self.mrnet_root = mrnet_root
        self.plane = plane
        self.task = task
        self.target_slices = int(target_slices)
        self.image_size = int(image_size)
        self.normalize = bool(normalize)
        self.mean = float(mean)
        self.std = float(std)
        self.multi_label = bool(multi_label)
        self.tasks = list(tasks) if tasks else ['abnormal', 'acl', 'meniscus']

        self.is_rijeka = bool(is_rijeka)

        self._force_mask_indices = [
            i for i, t in enumerate(self.tasks) if force_mask_tasks and t in force_mask_tasks
        ]

        labels = load_mrnet_labels(mrnet_root, split='valid')
        self.entries: List[dict] = []
        for _, row in labels.iterrows():
            case_id = row['case_id']
            path = mrnet_volume_path(mrnet_root, 'valid', plane, case_id)
            if not os.path.exists(path):
                continue
            if self.multi_label:
                label_val = [int(row.get(t, 0)) for t in self.tasks]
                for i in self._force_mask_indices:
                    label_val[i] = -1
            elif task == 'all':
                label_val = int(row.get('acl', 0))
            else:
                label_val = int(row.get(task, 0))
            self.entries.append({
                'case_id': case_id,
                'label': label_val,
                'src_volume_path': path,
                'plane': plane,
                'kind': 'original',
            })

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int):
        entry = self.entries[idx]
        v = np.load(entry['src_volume_path'])

        if v.dtype != np.uint8 and float(v.max()) <= 1.5:
            v = (v.astype(np.float32) * 255.0)
        if self.is_rijeka:
            v = preprocess_rijeka_volume(v, self.target_slices, self.image_size)
        else:
            v = preprocess_mrnet_volume(v, self.target_slices, self.image_size)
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
            'client_id': 'global',
        }
        return tensor, label, mask, meta

def mrnet_collate(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    labels = torch.stack([b[1] for b in batch], dim=0)
    masks = torch.stack([b[2] for b in batch], dim=0)
    metas = [b[3] for b in batch]
    return imgs, labels, masks, metas
