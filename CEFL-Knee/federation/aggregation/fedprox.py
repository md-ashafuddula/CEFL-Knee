from .fedavg import FedAvgAggregator

class FedProxAggregator(FedAvgAggregator):
    name = 'fedprox'

    def __init__(self, cfg, **kwargs):
        super().__init__(cfg, **kwargs)
        self.mu = float(cfg.get('federated', {}).get('mu', 0.01))

    def local_extra(self) -> dict:
        return {'mu': self.mu}
