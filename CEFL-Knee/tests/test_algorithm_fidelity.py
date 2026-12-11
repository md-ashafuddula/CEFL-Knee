import copy
import os
import sys

import pytest
import torch
import torch.nn as nn
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from training.local_trainer import run_local_epochs
from training.losses import build_classification_loss


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Linear(8, 5)
        self.classifier = nn.Linear(5, 3)
        self.dropout = nn.Identity()

    def forward_features(self, x):
        return torch.relu(self.body(x.flatten(1)))


def make_cfg(agg, **fed):
    cfg = yaml.safe_load(open(os.path.join(ROOT, 'config', 'config_medsplit.yaml')))
    cfg['federated']['local_epochs'] = 1
    cfg['federated'].setdefault(agg, {}).update(fed)
    cfg['training'].update(use_class_weights=False, lr=0.01, weight_decay=0.01, logit_clamp=0.0)
    cfg['logging']['verbose'] = False
    return cfg


def one_batch(labels):
    torch.manual_seed(0)
    imgs = torch.randn(1, 8)
    return [(imgs, torch.tensor([labels], dtype=torch.float32), torch.ones(1, 3), None)], imgs


def zeros_like_params(model):
    return {n: torch.zeros_like(p) for n, p in model.named_parameters()}


def test_scaffold_one_step_control_equals_gradient_at_start():
    torch.manual_seed(1)
    model = Tiny()
    loader, imgs = one_batch([1, 0, 1])
    cfg = make_cfg('scaffold')
    ref = copy.deepcopy(model)
    loss = build_classification_loss(cfg)(ref.classifier(ref.forward_features(imgs)), torch.tensor([[1., 0., 1.]]), pos_weight=None)
    loss.backward()
    info = run_local_epochs(model, loader, 'axial', 'client_0', cfg, 0, 'scaffold', {}, 'cpu',
                            scaffold_global_control=zeros_like_params(model), scaffold_client_control=zeros_like_params(model))
    assert info['num_local_steps'] == 1
    for n, p in ref.named_parameters():
        assert torch.allclose(info['new_client_control'][n], p.grad, atol=1e-6), n


def test_scaffold_correction_shifts_update_by_control_difference():
    torch.manual_seed(1)
    base = Tiny()
    loader, _ = one_batch([1, 0, 1])
    cfg = make_cfg('scaffold')
    gc = {n: torch.full_like(p, 0.5) for n, p in base.named_parameters()}
    plain, shifted = copy.deepcopy(base), copy.deepcopy(base)
    zero = zeros_like_params(base)
    run_local_epochs(plain, loader, 'axial', 'client_0', cfg, 0, 'scaffold', {}, 'cpu',
                     scaffold_global_control=zero, scaffold_client_control=zero)
    run_local_epochs(shifted, loader, 'axial', 'client_0', cfg, 0, 'scaffold', {}, 'cpu',
                     scaffold_global_control=gc, scaffold_client_control=zero)
    for (n, a), b in zip(plain.named_parameters(), shifted.parameters()):
        assert torch.allclose(a - b, torch.full_like(a, 0.01 * 0.5), atol=1e-6), n


@pytest.mark.parametrize('agg', ['scaffold', 'fednova'])
def test_sgd_assumptions_enforced(agg):
    loader, _ = one_batch([1, 0, 1])
    for bad in ({'optimizer': 'adam'}, {'momentum': 0.9}, {'weight_decay': 1e-3}):
        with pytest.raises(ValueError):
            run_local_epochs(Tiny(), loader, 'axial', 'client_0', make_cfg(agg, **bad), 0, agg, {}, 'cpu')


def test_scaffold_rejects_gradient_clipping():
    loader, _ = one_batch([1, 0, 1])
    with pytest.raises(ValueError):
        run_local_epochs(Tiny(), loader, 'axial', 'client_0', make_cfg('scaffold', grad_clip=1.0), 0, 'scaffold', {}, 'cpu')


@pytest.mark.parametrize('agg,extra', [('fedavg', {'optimizer': 'adam'}), ('fedavg', {'optimizer': 'sgd', 'momentum': 0.9}),
                                       ('fednova', {}), ('scaffold', {})])
def test_unsupervised_classifier_rows_do_not_move(agg, extra):
    torch.manual_seed(2)
    model = Tiny()
    before = {k: v.clone() for k, v in model.classifier.state_dict().items()}
    loader, _ = one_batch([1, -1, -1])
    cfg = make_cfg(agg, **extra)
    kwargs = {}
    if agg == 'scaffold':
        z = zeros_like_params(model)
        kwargs = dict(scaffold_global_control=z, scaffold_client_control=z)
    info = run_local_epochs(model, loader, 'axial', 'client_0', cfg, 0, agg, {}, 'cpu', **kwargs)
    assert info['num_local_steps'] >= 1
    after = model.classifier.state_dict()
    assert not torch.equal(after['weight'][0], before['weight'][0])
    assert torch.equal(after['weight'][1:], before['weight'][1:])
    assert torch.equal(after['bias'][1:], before['bias'][1:])


class _DS:
    labels = torch.tensor([[1., -1., -1.], [0., -1., -1.]])


class _Loader(list):
    dataset = _DS()


def _scaffold_round(mask):
    torch.manual_seed(3)
    model = Tiny()
    loader = _Loader(one_batch([1, -1, -1])[0])
    cfg = make_cfg('scaffold', mask_unlabeled_rows=mask)
    gc = {n: torch.full_like(p, 0.3) for n, p in model.named_parameters()}
    ci = {n: torch.full_like(p, -0.2) for n, p in model.named_parameters()}
    before = {k: v.clone() for k, v in model.classifier.state_dict().items()}
    info = run_local_epochs(model, loader, 'axial', 'client_0', cfg, 0, 'scaffold', {}, 'cpu',
                            scaffold_global_control=gc, scaffold_client_control=ci)
    return model, before, info, ci


def test_scaffold_default_correction_moves_unlabeled_rows_standard_behaviour():
    model, before, _, _ = _scaffold_round(False)
    assert not torch.equal(model.classifier.weight[1:], before['weight'][1:])


def test_scaffold_masked_option_freezes_unlabeled_rows_and_their_controls():
    model, before, info, ci = _scaffold_round(True)
    assert torch.equal(model.classifier.weight[1:], before['weight'][1:])
    assert torch.equal(model.classifier.bias[1:], before['bias'][1:])
    assert not torch.equal(model.classifier.weight[0], before['weight'][0])
    assert torch.equal(info['new_client_control']['classifier.weight'][1:], ci['classifier.weight'][1:])
    assert float(info['delta_client_control']['classifier.weight'][1:].abs().sum()) == 0.0
    assert float(info['delta_client_control']['classifier.bias'][1:].abs().sum()) == 0.0
