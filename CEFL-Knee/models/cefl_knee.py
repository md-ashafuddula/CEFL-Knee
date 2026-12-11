import math
from typing import Dict, Optional, Set, Tuple

import torch
import torch.nn as nn
from utils.naming import normalize_design

CONV_INDEX: Dict[str, int] = {'conv1': 0, 'conv2': 3, 'conv3': 6, 'conv4': 8, 'conv5': 10}
ALL_CONVS: Tuple[str, ...] = tuple(CONV_INDEX)

DESIGNS: Dict[str, Dict[str, Tuple[str, ...]]] = {
    'ffl_knee': {'full': ALL_CONVS, 'lora': ()},
    'pfl_knee': {'full': ('conv3', 'conv4', 'conv5'), 'lora': ()},
    'cefl_knee': {'full': (), 'lora': ('conv2', 'conv3', 'conv4', 'conv5')},
    'pfl_klora': {'full': (), 'lora': ('conv3', 'conv4', 'conv5')},
}

class LoRAConv2d(nn.Module):
    def __init__(self, base: nn.Conv2d, rank: int, alpha: float) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError(f'LoRA rank must be >= 1, got {rank}')
        self.base = base
        self.scale = float(alpha) / float(rank)
        self.lora_A = nn.Conv2d(base.in_channels, rank, base.kernel_size, stride=base.stride,
                                padding=base.padding, dilation=base.dilation, bias=False)
        self.lora_B = nn.Conv2d(rank, base.out_channels, 1, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scale * self.lora_B(self.lora_A(x))

class CEFLKneeBackbone(nn.Module):
    def __init__(self, design: str, num_tasks: int = 3, dropout: float = 0.3, pretrained: bool = True,
                 lora_rank: int = 32, lora_alpha: float = 64.0, mask_padded_slices: bool = True,
                 pad_value: Optional[float] = None) -> None:
        super().__init__()
        design = normalize_design(design)
        if design not in DESIGNS:
            raise ValueError(f'design must be one of {sorted(DESIGNS)}, got {design!r}')
        self.design = design
        self.num_tasks = int(num_tasks)
        self.mask_padded_slices = bool(mask_padded_slices)
        if pad_value is None:
            from data.preprocessing import MRNET_MEAN, MRNET_STD
            pad_value = (0.0 - float(MRNET_MEAN)) / float(MRNET_STD)
        self.pad_value = float(pad_value)

        import torchvision.models as tvm
        from torchvision.models import AlexNet_Weights
        self.features = tvm.alexnet(weights=AlexNet_Weights.DEFAULT if pretrained else None).features

        spec = DESIGNS[design]
        for name in spec['lora']:
            idx = CONV_INDEX[name]
            self.features[idx] = LoRAConv2d(self.features[idx], rank=int(lora_rank), alpha=float(lora_alpha))
        for name in ALL_CONVS:
            if name not in spec['full']:
                for p in self._base_conv(name).parameters():
                    p.requires_grad = False

        self._feat_dim = 256
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(self._feat_dim, self.num_tasks)
        self._shared_key_cache: Optional[Set[str]] = None

    def _base_conv(self, name: str) -> nn.Conv2d:
        m = self.features[CONV_INDEX[name]]
        return m.base if isinstance(m, LoRAConv2d) else m

    def _valid_slices(self, x: torch.Tensor) -> torch.Tensor:
        valid = (x[:, 0] - self.pad_value).abs().amax(dim=(-2, -1)) > 1e-4
        return valid | ~valid.any(dim=1, keepdim=True)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        B, C, S, H, W = x.shape
        valid = self._valid_slices(x) if self.mask_padded_slices else None
        t = x.permute(0, 2, 1, 3, 4).reshape(B * S, C, H, W).expand(-1, 3, -1, -1)
        d = self.features(t).mean(dim=(-2, -1)).reshape(B, S, -1)
        if valid is not None:
            d = d.masked_fill(~valid.unsqueeze(-1), float('-inf'))
        return d.max(dim=1).values

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.dropout(self.forward_features(x)))

    def shared_keys(self) -> Set[str]:
        if self._shared_key_cache is None:
            self._shared_key_cache = {n for n, p in self.named_parameters() if p.requires_grad}
        return set(self._shared_key_cache)

    def param_summary(self) -> Dict[str, int]:
        named = dict(self.named_parameters())
        trainable = sum(p.numel() for p in named.values() if p.requires_grad)
        return {'total': sum(p.numel() for p in named.values()), 'trainable': trainable,
                'shared': trainable, 'private_trainable': 0, 'feature_dim': self._feat_dim}

def build_backbone(model_cfg: dict) -> CEFLKneeBackbone:
    if str(model_cfg.get('design', '')).lower() == 'fedelnet':
        from .fedelnet import build_elnet
        return build_elnet(model_cfg)
    lora = dict(model_cfg.get('lora', {}) or {})
    return CEFLKneeBackbone(
        design=str(model_cfg.get('design', 'cefl_knee')),
        num_tasks=int(model_cfg.get('num_tasks', 1)),
        dropout=float(model_cfg.get('dropout', 0.3)),
        pretrained=bool(model_cfg.get('pretrained', True)),
        lora_rank=int(lora.get('rank', 32)),
        lora_alpha=float(lora.get('alpha', 64.0)),
        mask_padded_slices=bool(model_cfg.get('mask_padded_slices', True)),
    )

def get_feature_dim(model: nn.Module) -> int:
    return int(model._feat_dim)
