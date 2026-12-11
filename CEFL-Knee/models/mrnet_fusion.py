from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

PLANES = ('axial', 'coronal', 'sagittal')

class MRNetLogisticFusion:

    def __init__(self) -> None:
        self._heads: Dict[Tuple[str, ...], Any] = {}
        self._fit_stats: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def _subset_key(planes: Sequence[str]) -> Tuple[str, ...]:
        order = {p: i for i, p in enumerate(PLANES)}
        return tuple(sorted(planes, key=lambda p: order[p]))

    def fit(
        self,
        prob_cache: Dict[Tuple[str, ...], Tuple[np.ndarray, np.ndarray]],
    ) -> Dict[str, Dict[str, Any]]:
        from sklearn.linear_model import LogisticRegression

        stats: Dict[str, Dict[str, Any]] = {}
        for subset, (X, y) in prob_cache.items():
            key = '_'.join(subset)
            n = int(X.shape[0])
            n_pos = int(y.sum()) if n > 0 else 0
            if n == 0 or n_pos == 0 or n_pos == n:

                stats[key] = {'n_samples': n, 'n_positive': n_pos, 'fit': False}
                continue
            lr = LogisticRegression(solver='lbfgs', max_iter=1000)
            lr.fit(X, y)
            self._heads[subset] = lr
            stats[key] = {
                'n_samples': n,
                'n_positive': n_pos,
                'fit': True,
                'train_accuracy': float(lr.score(X, y)),
                'coefficients': {p: float(c) for p, c in zip(subset, lr.coef_[0])},
                'intercept': float(lr.intercept_[0]),
            }
        self._fit_stats = stats
        return stats

    def predict_proba(
        self,
        plane_probs: Dict[str, float],
        available_planes: Sequence[str],
    ) -> Tuple[float, List[str]]:
        present = [p for p in available_planes if p in plane_probs]
        if not present:
            return 0.5, []
        key = self._subset_key(present)
        if key in self._heads:
            X = np.array([[plane_probs[p] for p in key]])
            proba = float(self._heads[key].predict_proba(X)[0, 1])
            return proba, list(key)
        return float(np.mean([plane_probs[p] for p in present])), present

    def get_active_subsets(self) -> List[Tuple[str, ...]]:
        return list(self._heads.keys())

    def fit_stats(self) -> Dict[str, Dict[str, Any]]:
        return dict(self._fit_stats)
