# ReImplemented from Maxwell Tsai, ELNet (Oct 2020).
# https://github.com/mxtsai/ELNet
# Original license: GNU AGPL-3.0; see LICENSE_ELNET.
# Modified for batched multi-label federated training.
import math
import warnings
from typing import Dict, Set
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import kaiming_uniform_, kaiming_normal_

def weight_init(m, seed=2, init_type='uniform'):

    if isinstance(m, nn.Linear) or isinstance(m, nn.Conv2d):

        if init_type == 'normal':
            kaiming_normal_(m.weight)
        else:
            kaiming_uniform_(m.weight, a=math.sqrt(5))
    else:
        raise TypeError("cannnot initialize such weights")


def get_norm_layer(channels, norm_type='layer'):
    if norm_type == 'instance':
        layer = nn.GroupNorm(channels, channels)
    elif norm_type == 'batch':
        layer = nn.BatchNorm2d(channels)
    else:
        layer = nn.GroupNorm(1, channels)  # layer norm by default

    return layer


def conv_block(channels, kernel_size, dilation=1, repeats=2, normalization='layer', seed=2, init_type='uniform'):
    """
    :param channels: the input channel amount (same for output)
    :param kernel_size: 2D convolution kernel
    :param dilation: the dialation for the kernels of a conv block
    :param padding: amount of padding
    :param repeats: amount of repeats before added with identity
    :param normalization: the type of multi-slice normalization used
    :param seed: which seed of initial weights to use
    :param init_type: which type of Kaiming Init to use
    :return: nn.Sequential(for the given block)
    """

    conv_list = nn.ModuleList([])

    for i in range(repeats):
        conv2d = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=kernel_size,
                           dilation=dilation, stride=1, bias=False,
                           padding=(kernel_size + ((dilation - 1) * (kernel_size - 1))) // 2)
        weight_init(conv2d, seed=seed, init_type=init_type)
        conv_list.append(conv2d)

        #   Instance Normalization and Layer Normalization are just variations of Group Normalization
        #   https://pytorch.org/docs/stable/nn.html#groupnorm

        conv_list.append(get_norm_layer(channels, normalization))
        conv_list.append(nn.ReLU())

    return nn.Sequential(*conv_list)


def get_antialiasing_filter(kernel_size):
    """Get an integer specifying the 2D kernel size >>> returns a (1 x 1 x kernel_size x kernel_size)"""

    kernel_dict = {
        1: [[[[1.]]]],

        2: [[[[0.2500, 0.2500],
              [0.2500, 0.2500]]]],

        3: [[[[0.0625, 0.1250, 0.0625],
              [0.1250, 0.2500, 0.1250],
              [0.0625, 0.1250, 0.0625]]]],

        4: [[[[0.0156, 0.0469, 0.0469, 0.0156],
              [0.0469, 0.1406, 0.1406, 0.0469],
              [0.0469, 0.1406, 0.1406, 0.0469],
              [0.0156, 0.0469, 0.0469, 0.0156]]]],

        5: [[[[0.0039, 0.0156, 0.0234, 0.0156, 0.0039],
              [0.0156, 0.0625, 0.0938, 0.0625, 0.0156],
              [0.0234, 0.0938, 0.1406, 0.0938, 0.0234],
              [0.0156, 0.0625, 0.0938, 0.0625, 0.0156],
              [0.0039, 0.0156, 0.0234, 0.0156, 0.0039]]]],

        6: [[[[0.0010, 0.0049, 0.0098, 0.0098, 0.0049, 0.0010],
              [0.0049, 0.0244, 0.0488, 0.0488, 0.0244, 0.0049],
              [0.0098, 0.0488, 0.0977, 0.0977, 0.0488, 0.0098],
              [0.0098, 0.0488, 0.0977, 0.0977, 0.0488, 0.0098],
              [0.0049, 0.0244, 0.0488, 0.0488, 0.0244, 0.0049],
              [0.0010, 0.0049, 0.0098, 0.0098, 0.0049, 0.0010]]]],

        7: [[[[0.0002, 0.0015, 0.0037, 0.0049, 0.0037, 0.0015, 0.0002],
              [0.0015, 0.0088, 0.0220, 0.0293, 0.0220, 0.0088, 0.0015],
              [0.0037, 0.0220, 0.0549, 0.0732, 0.0549, 0.0220, 0.0037],
              [0.0049, 0.0293, 0.0732, 0.0977, 0.0732, 0.0293, 0.0049],
              [0.0037, 0.0220, 0.0549, 0.0732, 0.0549, 0.0220, 0.0037],
              [0.0015, 0.0088, 0.0220, 0.0293, 0.0220, 0.0088, 0.0015],
              [0.0002, 0.0015, 0.0037, 0.0049, 0.0037, 0.0015, 0.0002]]]]

    }

    if kernel_size in kernel_dict:
        return torch.Tensor(kernel_dict[kernel_size])
    else:
        raise ValueError('Unrecognized kernel size')


class BlurPool(nn.Module):

    def __init__(self, channels, stride, filter_size=5):
        super(BlurPool, self).__init__()
        self.channels = channels  # same input and output channels
        self.filter_size = filter_size
        self.stride = stride
        '''Kernel is a 1x5x5 kernel'''

        # repeat tensor from (1 x 1 x fs x fs) >>> (channels x 1 x fs x fs)
        self.register_buffer("kernel", get_antialiasing_filter(filter_size).repeat(self.channels, 1, 1, 1))

    def forward(self, x):
        """
        x is a tensor of dimension (batch, in_channels, height, width)
        - assume same input and output channels, and groups = 1
        - CURRENTLY DON'T SUPPORT PADDING
        """

        y = F.conv2d(input=x, weight=self.kernel, stride=self.stride, groups=self.channels)
        return y

class FedELNetBackbone(nn.Module):
    """Original K=4 ELNet spatial extractor; CEFL-Knee-compatible study head."""
    def __init__(self, num_tasks=3, dropout=0.3, mask_padded_slices=True,
                 pretrained=False, spatial_pool='max', pad_value=None):
        super().__init__()
        if pretrained:
            warnings.warn('FedELNet has no supplied pretrained weights; using random initialization.', stacklevel=2)
        if spatial_pool != 'max':
            warnings.warn('FedELNet uses original ELNet spatial max pooling, ignoring '+str(spatial_pool), stacklevel=2)
        self.design = 'fedelnet'
        self.num_tasks = int(num_tasks)
        self.mask_padded_slices = bool(mask_padded_slices)
        if pad_value is None:
            from data.preprocessing import MRNET_MEAN, MRNET_STD
            pad_value = -MRNET_MEAN / MRNET_STD
        self.pad_value = float(pad_value)
        self.K = 4
        self.norm_type = 'instance'
        self.weight_init_type = 'normal'
        # Original weight_init seed argument is unused; rely on experiment RNG.
        # Do not reset global RNG inside the model constructor.
        self.seed = None
        aa_filter_size = [5] * 5
        self.channel_config = [4 * self.K, 8 * self.K, 16 * self.K, 16 * self.K, 16 * self.K]

        self.conv_1 = nn.Conv2d(1, self.channel_config[0], kernel_size=7, stride=2, padding=3, bias=False)
        self.downsample_1 = BlurPool(channels=self.channel_config[0], stride=2, filter_size=aa_filter_size[0])
        self.norm_1 = get_norm_layer(self.channel_config[0], norm_type=self.norm_type)

        self.conv_2 = conv_block(self.channel_config[0], kernel_size=5, repeats=2, normalization=self.norm_type)
        self.conv_2_to_3 = nn.Conv2d(self.channel_config[0], self.channel_config[1], kernel_size=5, stride=1, padding=2,
                                     bias=False)
        self.downsample_2 = BlurPool(channels=self.channel_config[1], stride=2, filter_size=aa_filter_size[1])

        self.conv_3 = conv_block(self.channel_config[1], kernel_size=3, repeats=2, normalization=self.norm_type)
        self.conv_3_to_4 = nn.Conv2d(self.channel_config[1], self.channel_config[2], kernel_size=3, stride=1, padding=1,
                                     bias=False)
        self.downsample_3 = BlurPool(channels=self.channel_config[2], stride=2, filter_size=aa_filter_size[2])

        self.conv_4 = conv_block(self.channel_config[2], kernel_size=3, repeats=1, normalization=self.norm_type)
        self.conv_4_to_5 = nn.Conv2d(self.channel_config[2], self.channel_config[3], kernel_size=3, stride=1, padding=1,
                                     bias=False)
        self.downsample_4 = BlurPool(channels=self.channel_config[3], stride=2, filter_size=aa_filter_size[3])

        self.conv_5 = conv_block(self.channel_config[3], kernel_size=3, repeats=1, normalization=self.norm_type)
        self.conv_5_to_6 = nn.Conv2d(self.channel_config[3], self.channel_config[4], kernel_size=3, stride=1, padding=1,
                                     bias=False)
        self.downsample_5 = BlurPool(channels=self.channel_config[4], stride=2, filter_size=aa_filter_size[4])

        self._feat_dim = self.channel_config[4]
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(self._feat_dim, self.num_tasks)

        weight_init(self.conv_1, self.seed, self.weight_init_type)
        weight_init(self.conv_2_to_3, self.seed, self.weight_init_type)
        weight_init(self.conv_3_to_4, self.seed, self.weight_init_type)
        weight_init(self.conv_4_to_5, self.seed, self.weight_init_type)
        weight_init(self.conv_5_to_6, self.seed, self.weight_init_type)
        weight_init(self.classifier, self.seed, self.weight_init_type)

    def _valid_slices(self, x):
        valid = (x[:, 0] - self.pad_value).abs().amax(dim=(-2, -1)) > 1e-4
        return valid | ~valid.any(dim=1, keepdim=True)

    def slice_features(self, x):
        x = self.downsample_1(F.relu(self.norm_1(self.conv_1(x))))
        x = self.downsample_2(F.relu(self.conv_2_to_3(x + self.conv_2(x))))
        x = self.downsample_3(F.relu(self.conv_3_to_4(x + self.conv_3(x))))
        x = self.downsample_4(F.relu(self.conv_4_to_5(x + self.conv_4(x))))
        x = self.downsample_5(F.relu(self.conv_5_to_6(x + self.conv_5(x))))
        return F.adaptive_max_pool2d(x, 1).flatten(1)

    def forward_features(self, x):
        if x.ndim != 5 or x.shape[1] != 1:
            raise ValueError('FedELNet expects [B,1,S,H,W]')
        B, C, S, H, W = x.shape
        if min(H, W) < 249:
            raise ValueError('Original five unpadded BlurPool stages require H,W >= 249; use 256.')
        valid = self._valid_slices(x) if self.mask_padded_slices else None
        t = x.permute(0, 2, 1, 3, 4).reshape(B*S, C, H, W)
        d = self.slice_features(t).reshape(B, S, self._feat_dim)
        if valid is not None:
            d = d.masked_fill(~valid.unsqueeze(-1), float('-inf'))
        return d.max(dim=1).values

    def forward(self, x):
        return self.classifier(self.dropout(self.forward_features(x)))

    def shared_keys(self) -> Set[str]:
        return {n for n, p in self.named_parameters() if p.requires_grad}

    def param_summary(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        shared = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return dict(total=total, trainable=shared, shared=shared,
                    private_trainable=0, feature_dim=self._feat_dim)


def build_elnet(model_cfg):
    return FedELNetBackbone(num_tasks=int(model_cfg.get('num_tasks', 1)),
                            dropout=float(model_cfg.get('dropout', 0.3)),
                            mask_padded_slices=bool(model_cfg.get('mask_padded_slices', True)),
                            pretrained=bool(model_cfg.get('pretrained', False)),
                            spatial_pool=str(model_cfg.get('spatial_pool', 'max')))


def resolve_elnet_config(cfg):
    """Record effective backbone settings without modifying source YAML files."""
    if str(cfg['model'].get('design', '')).lower() == 'fedelnet':
        cfg['model']['pretrained'] = False
        cfg['model']['spatial_pool'] = 'max'
