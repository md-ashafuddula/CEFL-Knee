from .cefl_knee import CEFLKneeBackbone, LoRAConv2d, DESIGNS, build_backbone, get_feature_dim
from .mrnet_fusion import MRNetLogisticFusion

from .fedelnet import FedELNetBackbone, resolve_elnet_config
DESIGNS = {**DESIGNS, 'fedelnet': {'full': ('elnet',), 'lora': ()}}
