from typing import Any, Dict, List, Tuple

import torch

BYTES_PER_COUNT = 4
SERIES = tuple((d, k) for d in ('uplink', 'downlink') for k in ('weights', 'protos', 'control'))


def state_dict_bytes(state_dict: Dict[Any, torch.Tensor]) -> int:
    if state_dict is None:
        return 0
    return sum(int(v.numel()) * int(v.element_size()) for v in state_dict.values() if torch.is_tensor(v))


class CommCostTracker:

    def __init__(self) -> None:
        self.rounds: List[int] = []
        self.series: Dict[Tuple[str, str], List[int]] = {s: [] for s in SERIES}
        self.entries: List[List[Any]] = []
        self._pending: List[List[Any]] = []
        self.last_round_breakdown: Dict[str, Dict[str, Dict[str, int]]] = {}

    def log(self, round_id: int, client_id: str, plane: str, direction: str, kind: str, nbytes: int) -> None:
        if nbytes <= 0:
            return
        self._pending.append([int(round_id), client_id, plane, direction, kind, int(nbytes)])

    def close_round(self, round_id: int) -> None:
        sums = {s: 0 for s in SERIES}
        breakdown: Dict[str, Dict[str, Dict[str, int]]] = {}
        for _, cid, plane, direction, kind, nbytes in self._pending:
            sums[(direction, kind)] += nbytes
            slot = breakdown.setdefault(cid, {}).setdefault(plane, {'uplink_bytes': 0, 'downlink_bytes': 0})
            slot[f'{direction}_bytes'] += nbytes
        self.rounds.append(int(round_id))
        for s in SERIES:
            self.series[s].append(sums[s])
        self.entries.extend(self._pending)
        self._pending = []
        self.last_round_breakdown = breakdown

    def _total(self, direction: str) -> int:
        return sum(sum(v) for (d, _), v in self.series.items() if d == direction)

    def total_uplink(self) -> int:
        return self._total('uplink')

    def total_downlink(self) -> int:
        return self._total('downlink')

    def total(self) -> int:
        return self.total_uplink() + self.total_downlink()

    def per_round_total(self) -> List[int]:
        return [sum(self.series[s][i] for s in SERIES) for i in range(len(self.rounds))]

    def restore(self, snapshot: Dict[str, Any]) -> None:
        self.rounds = list(snapshot.get('rounds', []))
        for d, k in SERIES:
            values = list(snapshot.get(f'{d}_{k}_bytes', []))
            if len(values) != len(self.rounds):
                raise RuntimeError(f'Communication history for {d}_{k} does not match rounds')
            self.series[(d, k)] = values
        self.entries = [list(e) for e in snapshot.get('entries', [])]
        self._pending = []

    def summary(self) -> Dict[str, Any]:
        by_client_plane: Dict[str, Dict[str, Dict[str, int]]] = {}
        for _, cid, plane, direction, _, nbytes in self.entries:
            slot = by_client_plane.setdefault(cid, {}).setdefault(plane, {'uplink_bytes': 0, 'downlink_bytes': 0})
            slot[f'{direction}_bytes'] += nbytes
        out: Dict[str, Any] = {'rounds': list(self.rounds)}
        for d, k in SERIES:
            out[f'{d}_{k}_bytes'] = list(self.series[(d, k)])
        out.update({
            'total_uplink_bytes': self.total_uplink(),
            'total_downlink_bytes': self.total_downlink(),
            'total_bytes': self.total(),
            'total_MB': self.total() / 1e6,
            'round0_distribution_bytes': sum(e[5] for e in self.entries if e[0] == 0 and e[3] == 'downlink'),
            'counted_exchanges': 'server-to-client distribution at the start of every round (round 0 included) '
                                 'and client-to-server upload at the end of every round; modeled tensor bytes only',
            'by_client_plane': by_client_plane,
            'entries': [list(e) for e in self.entries],
        })
        return out
