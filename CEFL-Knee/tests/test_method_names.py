import sys
from pathlib import Path
import pytest
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import build_backbone
from utils.naming import DESIGN_LABEL, SHARED_PARAMS, run_name, parse_run_name

@pytest.mark.parametrize('design', list(DESIGN_LABEL))
def test_model_state_roundtrip(design):
    cfg = dict(num_tasks=3, pretrained=False)
    torch.manual_seed(42)
    a = build_backbone(dict(cfg, design=design))
    torch.manual_seed(42)
    b = build_backbone(dict(cfg, design=design))
    assert a.shared_keys() == b.shared_keys()
    assert a.param_summary() == b.param_summary()
    assert b.param_summary()['shared'] == SHARED_PARAMS[design]
    assert a.state_dict().keys() == b.state_dict().keys()
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
    b.load_state_dict(a.state_dict(), strict=True)
    size = 256 if design == "fedelnet" else 64
    x = torch.randn(1, 1, 2, size, size)
    a.eval(); b.eval()
    with torch.no_grad():
        assert torch.equal(a(x), b(x))

@pytest.mark.parametrize('design', list(DESIGN_LABEL))
def test_publication_run_names(design):
    args = ('multilabel_c4', design, 'fedavg', 42)
    assert run_name(*args) == f'multilabel_c4_{DESIGN_LABEL[design]}_FedAvg_s42'
    assert parse_run_name(run_name(*args)) == args
