from .fedavg import FedAvgAggregator

class MOONAggregator(FedAvgAggregator):
    name = 'moon'

    def __init__(self, cfg, **kwargs):
        super().__init__(cfg, **kwargs)
        fed = cfg.get('federated', {})
        self.contrastive_weight = float(fed.get('contrastive_weight', 0.3))
        self.temperature = float(fed.get('temperature', 0.5))

    def local_extra(self) -> dict:
        return {'contrastive_weight': self.contrastive_weight, 'temperature': self.temperature}
