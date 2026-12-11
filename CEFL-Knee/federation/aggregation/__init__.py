from .fedavg import FedAvgAggregator
from .fedprox import FedProxAggregator
from .moon import MOONAggregator
from .fednova import FedNovaAggregator

AGGREGATORS = {
    'fedavg': FedAvgAggregator,
    'moon': MOONAggregator,
    'fedprox': FedProxAggregator,
    'fednova': FedNovaAggregator,
}

def build_aggregator(name: str, cfg: dict, **kwargs):
    name = (name or 'fedavg').lower()
    if name not in AGGREGATORS:
        raise ValueError(f'Unknown aggregation strategy: {name}. Choices: {list(AGGREGATORS)}')
    return AGGREGATORS[name](cfg, **kwargs)
