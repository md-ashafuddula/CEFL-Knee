import torch
from models import build_backbone, resolve_elnet_config
from utils.naming import run_name, parse_run_name
from training.final_eval import build_per_client_models


def make():
    return build_backbone(dict(design='fedelnet', num_tasks=3, pretrained=False, spatial_pool='max'))


def test_shape_grad_and_padding():
    m = make()
    x = torch.randn(2, 1, 2, 256, 256)
    m(x).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    m.eval()
    with torch.no_grad():
        padded = torch.cat([x, torch.full_like(x[:, :, :1], m.pad_value)], dim=2)
        assert m(x).shape == (2, 3)
        assert torch.allclose(m(x), m(padded), atol=1e-6, rtol=1e-5)
        assert torch.isfinite(m(torch.full_like(x, m.pad_value))).all()
        assert torch.allclose(m.forward_features(x), torch.cat([m.forward_features(v[None]) for v in x]), atol=1e-6, rtol=1e-5)
    assert m.shared_keys() == set(dict(m.named_parameters()))
    assert not any('kernel' in k for k in m.shared_keys())


def test_config_and_checkpoint():
    cfg = {'model': {'design': 'fedelnet', 'pretrained': True, 'spatial_pool': 'gem'}, 'experiment': {'tasks': ['abnormal','acl','meniscus']}}
    resolve_elnet_config(cfg)
    assert cfg['model']['pretrained'] is False and cfg['model']['spatial_pool'] == 'max'
    m = make().eval()
    ckpt = {'per_client_weights': {'client_0': {'axial': m.state_dict()}}}
    restored = build_per_client_models(cfg, ckpt, 'cpu')['client_0']['axial']
    x = torch.randn(1, 1, 2, 256, 256)
    with torch.no_grad():
        assert torch.equal(m(x), restored(x))
    assert parse_run_name(run_name('multilabel_c4', 'fedelnet', 'fedavg', 42)) == ('multilabel_c4','fedelnet','fedavg',42)
