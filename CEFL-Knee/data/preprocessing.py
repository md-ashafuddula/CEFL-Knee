from typing import Tuple
import numpy as np

try:
    from scipy.ndimage import zoom as ndi_zoom
except Exception:
    ndi_zoom = None

def center_crop_or_pad_slices(volume: np.ndarray, target_slices: int) -> np.ndarray:
    assert volume.ndim == 3, f'expected (S,H,W), got {volume.shape}'
    s = volume.shape[0]
    if s == target_slices:
        return volume
    if s > target_slices:
        start = (s - target_slices) // 2
        return volume[start:start + target_slices]

    pad_total = target_slices - s
    pad_left = pad_total // 2
    pad_right = pad_total - pad_left
    pad_width = ((pad_left, pad_right), (0, 0), (0, 0))
    return np.pad(volume, pad_width, mode='constant', constant_values=0)

def _slice_entropy(slice_2d: np.ndarray, bins: int = 32) -> float:
    hist, _ = np.histogram(slice_2d, bins=bins, range=(slice_2d.min(), slice_2d.max() + 1e-6))
    p = hist.astype(np.float64)
    total = p.sum()
    if total <= 0:
        return 0.0
    p /= total
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))

def entropy_select_slices(volume: np.ndarray, target_slices: int) -> np.ndarray:
    assert volume.ndim == 3, f'expected (S,H,W), got {volume.shape}'
    s = volume.shape[0]
    if s <= target_slices:
        return center_crop_or_pad_slices(volume, target_slices)
    ent = np.array([_slice_entropy(volume[i]) for i in range(s)], dtype=np.float64)

    top_idx = np.argpartition(-ent, target_slices - 1)[:target_slices]
    top_idx = np.sort(top_idx)
    return volume[top_idx]

def resize_volume_xy(volume: np.ndarray, image_size: int) -> np.ndarray:
    assert volume.ndim == 3
    if volume.shape[1] == image_size and volume.shape[2] == image_size:
        return volume
    if ndi_zoom is None:
        raise RuntimeError('scipy is required for resize_volume_xy')
    zy = image_size / volume.shape[1]
    zx = image_size / volume.shape[2]
    return ndi_zoom(volume, zoom=(1.0, zy, zx), order=1).astype(volume.dtype)

def resize_volume_3d(volume: np.ndarray, target_shape: Tuple[int, int, int]) -> np.ndarray:
    assert volume.ndim == 3
    if tuple(volume.shape) == tuple(target_shape):
        return volume
    if ndi_zoom is None:
        raise RuntimeError('scipy is required for resize_volume_3d')
    zooms = tuple(t / s for t, s in zip(target_shape, volume.shape))
    return ndi_zoom(volume, zoom=zooms, order=1).astype(volume.dtype)

MRNET_MEAN = 58.09
MRNET_STD = 49.73
MAX_PIXEL_VAL = 255.0

def normalize_intensity(
    volume: np.ndarray,
    mean: float = MRNET_MEAN,
    std: float = MRNET_STD,
) -> np.ndarray:
    v = volume.astype(np.float32)
    v = (v - float(mean)) / (float(std) + 1e-8)
    return v


def preprocess_mrnet_volume(
    volume: np.ndarray,
    target_slices: int,
    image_size: int,
) -> np.ndarray:
    v = center_crop_or_pad_slices(volume, target_slices)
    v = resize_volume_xy(v, image_size)
    return v

def preprocess_rijeka_volume(
    volume: np.ndarray,
    target_slices: int,
    image_size: int,
) -> np.ndarray:
    v = entropy_select_slices(volume, target_slices)
    v = resize_volume_xy(v, image_size)
    return v
