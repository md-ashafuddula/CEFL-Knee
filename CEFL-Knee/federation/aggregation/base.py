from typing import Dict, List, Optional, Set

import torch

PLANE_TO_IDX = {'axial': 0, 'coronal': 1, 'sagittal': 2}

def group_by_plane(client_updates: List[dict]) -> Dict[str, List[dict]]:
    per_plane: Dict[str, List[dict]] = {}
    for upd in client_updates:
        p = upd.get('plane')
        if p is None or upd.get('weights') is None:
            continue
        mask = upd.get('plane_mask')
        if mask is not None and float(mask[PLANE_TO_IDX[p]].item()) < 0.5:
            continue
        per_plane.setdefault(p, []).append(upd)
    return per_plane

def weighted_average(updates: List[dict]) -> Dict[str, torch.Tensor]:
    total = sum(int(u['num_samples']) for u in updates)
    avg: Optional[Dict[str, torch.Tensor]] = None
    for u in updates:
        w = int(u['num_samples']) / total
        if avg is None:
            avg = {k: v.detach().clone().float() * w for k, v in u['weights'].items()}
        else:
            for k, v in u['weights'].items():
                avg[k] += v.detach().float() * w
    return avg

class Aggregator:
    name = 'base'
    shares_weights = True
    personalized = True

    def __init__(self, cfg: dict, **kwargs) -> None:
        self.cfg = cfg
        self.global_weights: Dict[str, Dict[str, torch.Tensor]] = {}
        self.shared_keys: Dict[str, Set[str]] = {}

    def set_shared_keys(self, plane: str, keys: Set[str]) -> None:
        self.shared_keys[plane] = set(keys)

    def shared_subset(self, plane: str, state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        keys = self.shared_keys.get(plane)
        if keys is None:
            raise RuntimeError(f'shared keys for plane {plane!r} were never registered')
        return {k: v for k, v in state.items() if k in keys}

    def validate(self, client_updates: List[dict]) -> None:
        for upd in client_updates:
            plane, w = upd.get('plane'), upd.get('weights')
            if plane is None or w is None:
                continue
            expected = self.shared_keys.get(plane)
            if expected is None:
                raise RuntimeError(f'shared keys for plane {plane!r} were never registered')
            got = set(w.keys())
            if got - expected:
                raise RuntimeError(f"{upd.get('client_id')}/{plane} uploaded non-shared parameters {sorted(got - expected)[:5]}")
            if expected - got:
                raise RuntimeError(f"{upd.get('client_id')}/{plane} upload is missing shared parameters {sorted(expected - got)[:5]}")

    def local_extra(self) -> dict:
        return {}

    def aggregate(self, client_updates: List[dict], round_id: int = 0):
        return self.aggregate_weights(client_updates, round_id=round_id)

    def distribute(self, client_id: str, plane: str, **kwargs):
        return self.global_weights.get(plane, {})

