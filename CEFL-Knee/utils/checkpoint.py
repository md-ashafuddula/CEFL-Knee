import os
import glob
import tempfile
import torch
from typing import Any, Dict, Optional

def save_checkpoint(
    state: Dict[str, Any],
    checkpoint_dir: str,
    filename: str,
) -> str:
    os.makedirs(checkpoint_dir, exist_ok=True)
    path = os.path.join(checkpoint_dir, filename)

    fd, temporary = tempfile.mkstemp(prefix='.checkpoint_', suffix='.tmp', dir=checkpoint_dir)
    os.close(fd)
    try:
        torch.save(state, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
    return path

def load_checkpoint(path: str, map_location: Optional[str] = 'cpu') -> Dict[str, Any]:
    if not os.path.exists(path):
        raise FileNotFoundError(f'Checkpoint not found: {path}')

    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)

def save_best_checkpoint(
    checkpoint_dir: str,
    round_id: int,
    metric_name: str,
    metric_value: float,
    payload: Dict[str, Any],
) -> str:
    payload = dict(payload)
    payload.update({
        'round': round_id,
        'metric_name': metric_name,
        'metric_value': metric_value,
    })
    path = save_checkpoint(
        payload,
        checkpoint_dir,
        filename=f'best_{metric_name}.pt',
    )

    for pattern in ('round_*.pt', 'best_*.pt'):
        for old_path in glob.glob(os.path.join(checkpoint_dir, pattern)):
            if os.path.abspath(old_path) != os.path.abspath(path):
                os.remove(old_path)
    return path

def find_latest_checkpoint(checkpoint_dir: str) -> Optional[str]:
    if not os.path.isdir(checkpoint_dir):
        return None
    last = os.path.join(checkpoint_dir, 'last.pt')
    if os.path.isfile(last):
        return last
    candidates = sorted(glob.glob(os.path.join(checkpoint_dir, 'round_*.pt')))
    if candidates:
        return candidates[-1]
    best = glob.glob(os.path.join(checkpoint_dir, 'best_*.pt'))
    return max(best, key=os.path.getmtime) if best else None

class BestMetricTracker:

    def __init__(self, metric_name: str = 'auc', mode: str = 'max') -> None:
        assert mode in ('max', 'min')
        self.metric_name = metric_name
        self.mode = mode
        self.best_value: Optional[float] = None
        self.best_round: Optional[int] = None

    def is_better(self, value: float) -> bool:
        if self.best_value is None:
            return True
        if self.mode == 'max':
            return value > self.best_value
        return value < self.best_value

    def update(self, value: float, round_id: int) -> bool:
        if self.is_better(value):
            self.best_value = float(value)
            self.best_round = int(round_id)
            return True
        return False
