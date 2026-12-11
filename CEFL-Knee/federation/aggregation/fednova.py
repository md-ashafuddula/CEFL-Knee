from typing import Dict, List

import torch

from .base import Aggregator, group_by_plane, weighted_average

class FedNovaAggregator(Aggregator):
    name = 'fednova'

    def aggregate_weights(self, client_updates: List[dict], round_id: int = 0) -> Dict[str, Dict[str, torch.Tensor]]:
        self.validate(client_updates)
        new_global = {}
        for plane, updates in group_by_plane(client_updates).items():
            updates = [u for u in updates if int(u.get('num_local_steps', 0)) > 0]
            total_n = sum(int(u['num_samples']) for u in updates)
            if total_n <= 0:
                continue
            x_global = self.global_weights.get(plane)
            if x_global is None:
                new_global[plane] = weighted_average(updates)
            else:
                tau_eff = sum(int(u['num_samples']) / total_n * int(u['num_local_steps']) for u in updates)
                direction = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in x_global.items()}
                for u in updates:
                    p_i = int(u['num_samples']) / total_n
                    tau_i = int(u['num_local_steps'])
                    for k, v in u['weights'].items():
                        direction[k] += p_i * (x_global[k].float() - v.detach().float()) / tau_i
                new_global[plane] = {k: x_global[k].float() - tau_eff * direction[k] for k in x_global}
        self.global_weights.update(new_global)
        return new_global
