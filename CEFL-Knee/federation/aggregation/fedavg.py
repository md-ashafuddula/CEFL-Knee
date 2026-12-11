from typing import Dict, List

import torch

from .base import Aggregator, group_by_plane, weighted_average

class FedAvgAggregator(Aggregator):
    name = 'fedavg'

    def aggregate_weights(self, client_updates: List[dict], round_id: int = 0) -> Dict[str, Dict[str, torch.Tensor]]:
        self.validate(client_updates)
        new_global = {}
        for plane, updates in group_by_plane(client_updates).items():
            if sum(int(u['num_samples']) for u in updates) <= 0:
                continue
            new_global[plane] = weighted_average(updates)
        self.global_weights.update(new_global)
        return new_global
