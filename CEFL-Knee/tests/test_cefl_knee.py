import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from federation.aggregation import AGGREGATORS, build_aggregator
from models import CEFLKneeBackbone, build_backbone
from training.losses import fedproto_loss, proto_key
from utils.naming import SHARED_PARAMS, parse_run_name, run_name

def make(design):
    return build_backbone(dict(design=design, num_tasks=3, pretrained=False, spatial_pool='max' if design == 'fedelnet' else 'gap'))

@pytest.mark.parametrize('design', list(SHARED_PARAMS))
def test_shared_param_counts(design):
    m = make(design)
    keys = m.shared_keys()
    n = sum(p.numel() for k, p in m.named_parameters() if k in keys)
    assert n == SHARED_PARAMS[design]
    assert all(dict(m.named_parameters())[k].requires_grad for k in keys)
    assert m.param_summary()['shared'] == SHARED_PARAMS[design]

def test_mb_per_transfer_decimal():
    assert round(SHARED_PARAMS['ffl_knee'] * 4 / 1e6, 2) == 9.88
    assert round(SHARED_PARAMS['pfl_knee'] * 4 / 1e6, 2) == 8.56
    assert round(SHARED_PARAMS['cefl_knee'] * 4 / 1e6, 2) == 1.31
    assert round(SHARED_PARAMS['pfl_klora'] * 4 / 1e6, 2) == 1.08

def test_frozen_not_shared_and_forward_shape():
    m = make('cefl_knee').eval()
    assert not any('lora_' not in k and 'classifier' not in k for k in m.shared_keys())
    x = torch.randn(1, 1, 5, 64, 64)
    assert m(x).shape == (1, 3)

def test_lora_starts_as_identity():
    m = make('cefl_knee')
    lb = [p for n, p in m.named_parameters() if n.endswith('lora_B') or '.lora_B' in n]
    assert lb and all(float(p.detach().abs().sum()) == 0.0 for p in lb)

def cfg():
    return {'federated': {'mu': 0.01, 'fedproto': {'lambda_proto': 1.0}}}

def upd(cid, plane, w, n, steps=2, **kw):
    return dict(client_id=cid, plane=plane, weights=w, num_samples=n, num_local_steps=steps, **kw)

def agg_for(name, keys=('a', 'b')):
    a = build_aggregator(name, cfg())
    for p in ('axial', 'coronal', 'sagittal'):
        a.set_shared_keys(p, set(keys))
    return a

@pytest.mark.parametrize('name', ['fedavg', 'fedprox', 'moon'])
def test_weighted_average(name):
    a = agg_for(name)
    w1 = {'a': torch.ones(2), 'b': torch.zeros(2)}
    w2 = {'a': torch.full((2,), 4.0), 'b': torch.ones(2)}
    out = a.aggregate([upd('c0', 'axial', w1, 1), upd('c1', 'axial', w2, 3)])
    assert torch.allclose(out['axial']['a'], torch.full((2,), 3.25))
    assert torch.allclose(out['axial']['b'], torch.full((2,), 0.75))

def test_planes_are_aggregated_separately_and_mask_respected():
    a = agg_for('fedavg')
    w = {'a': torch.ones(1), 'b': torch.ones(1)}
    mask = torch.tensor([1., 1., 0.])
    out = a.aggregate([upd('c0', 'axial', w, 1, plane_mask=mask), upd('c0', 'sagittal', w, 1, plane_mask=mask)])
    assert set(out) == {'axial'}

def test_validate_rejects_extra_and_missing_keys():
    a = agg_for('fedavg')
    with pytest.raises(RuntimeError):
        a.aggregate([upd('c0', 'axial', {'a': torch.ones(1), 'b': torch.ones(1), 'x': torch.ones(1)}, 1)])
    with pytest.raises(RuntimeError):
        a.aggregate([upd('c0', 'axial', {'a': torch.ones(1)}, 1)])

def test_fednova_matches_fedavg_with_equal_steps():
    a, b = agg_for('fednova'), agg_for('fedavg')
    x0 = {'a': torch.zeros(3), 'b': torch.zeros(3)}
    a.global_weights['axial'] = x0
    w1 = {'a': torch.ones(3), 'b': torch.ones(3)}
    w2 = {'a': torch.full((3,), 3.0), 'b': torch.full((3,), 3.0)}
    ups = [upd('c0', 'axial', w1, 1, steps=4), upd('c1', 'axial', w2, 1, steps=4)]
    assert torch.allclose(a.aggregate(ups)['axial']['a'], b.aggregate(ups)['axial']['a'])

def test_fednova_normalises_unequal_steps():
    a = agg_for('fednova')
    a.global_weights['axial'] = {'a': torch.zeros(1), 'b': torch.zeros(1)}
    w1 = {'a': torch.full((1,), -2.0), 'b': torch.zeros(1)}
    w2 = {'a': torch.full((1,), -8.0), 'b': torch.zeros(1)}
    out = a.aggregate([upd('c0', 'axial', w1, 1, steps=1), upd('c1', 'axial', w2, 1, steps=4)])
    assert out['axial']['a'].item() == pytest.approx(-5.0)

def test_fedproto_aggregation_count_weighted_and_bytes():
    a = agg_for('fedproto')
    p = lambda v: {proto_key(0, 1): torch.full((4,), v)}
    out = a.aggregate([
        upd('c0', 'axial', None, 1, prototypes=p(1.0), proto_counts={proto_key(0, 1): 1}),
        upd('c1', 'axial', None, 1, prototypes=p(5.0), proto_counts={proto_key(0, 1): 3}),
    ])
    assert torch.allclose(out['axial'][proto_key(0, 1)], torch.full((4,), 4.0))
    assert not a.shares_weights

def test_fedproto_loss():
    f = torch.zeros(2, 4)
    labels = torch.tensor([[1, 0, -1], [1, 0, -1]])
    protos = {proto_key(0, 1): torch.ones(4), proto_key(1, 0): torch.ones(4)}
    assert fedproto_loss(f, labels, protos).item() == pytest.approx(1.0)
    assert fedproto_loss(f, labels, {}).item() == 0.0

def test_all_aggregators_registered():
    assert set(AGGREGATORS) == {'fedavg', 'moon', 'fedprox', 'scaffold', 'fednova', 'fedproto'}

def test_run_name_roundtrip():
    n = run_name('medsplit', 'cefl_knee', 'fedproto', 44)
    assert n == 'medsplit_CEFL-Knee_FedProto_s44'
    assert parse_run_name(n) == ('medsplit', 'cefl_knee', 'fedproto', 44)
    assert parse_run_name('garbage') is None
