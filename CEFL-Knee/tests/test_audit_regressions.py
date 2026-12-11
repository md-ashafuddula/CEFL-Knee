import json

import numpy as np
import pytest
import torch

from data.partition import detect_client_data_sources
from data.mrnet_dataset import MRNetPlaneDataset
from training.local_trainer import _update_client_control
from utils.comm_cost import CommCostTracker
from utils.checkpoint import find_latest_checkpoint


def test_legacy_medsplit_manifest_recovers_source_from_summary(tmp_path):
    (tmp_path / 'med_split_summary.json').write_text(json.dumps({
        'client_0': {'source': 'mrnet'}, 'client_1': {'source': 'rijeka'}}))
    d = tmp_path / 'client_1' / 'sagittal'
    d.mkdir(parents=True)
    (d / 'train_manifest.json').write_text(json.dumps([{'case_id': '0001', 'kind': 'original'}]))
    (d / 'tune_manifest.json').write_text('[]')
    assert detect_client_data_sources(str(tmp_path), ['client_1']) == {'client_1': 'rijeka'}


def test_rijeka_mask_lookup_legacy_manifest(tmp_path):
    d = tmp_path / 'client_1' / 'sagittal'
    d.mkdir(parents=True)
    v = np.ones((3, 32, 32), dtype=np.uint8)
    np.save(tmp_path / 'v.npy', v)
    (d / 'train_manifest.json').write_text(json.dumps([{
        'case_id': '0001', 'src_volume_path': str(tmp_path / 'v.npy'), 'kind': 'original'}]))
    ds = MRNetPlaneDataset(str(tmp_path), 'client_1', 'sagittal', 'train', ['sagittal'],
                            image_size=32, target_slices=3, multi_label=True,
                            multitask_label_lookup={'0001': [-1, 1, -1]}, source_override='rijeka')
    assert ds.manifest[0]['source'] == 'rijeka'
    assert ds[0][1].tolist() == [-1, 1, -1]


def test_scaffold_control_uses_per_parameter_lr():
    ci, delta = _update_client_control({}, {},
        {'features.lora_A': torch.tensor([1.]), 'classifier.weight': torch.tensor([1.])},
        {'features.lora_A': torch.tensor([0.8]), 'classifier.weight': torch.tensor([0.8])},
        {'features.lora_A': 0.1, 'classifier.weight': 0.01}, 2)
    assert delta['features.lora_A'].item() == pytest.approx(1.)
    assert delta['classifier.weight'].item() == pytest.approx(10.)


def test_comm_resume_roundtrip_and_last_checkpoint(tmp_path):
    tracker = CommCostTracker()
    tracker.log(0, 'c0', 'axial', 'downlink', 'weights', 45)
    tracker.log(0, 'c0', 'axial', 'uplink', 'weights', 23)
    tracker.log(0, 'c1', 'sagittal', 'uplink', 'control', 7)
    tracker.close_round(0)
    new = CommCostTracker()
    new.restore(tracker.summary())
    assert new.total() == tracker.total() == 75
    assert new.per_round_total() == tracker.per_round_total() == [75]
    assert new.summary()['by_client_plane']['c0']['axial'] == {'uplink_bytes': 23, 'downlink_bytes': 45}
    assert new.summary()['round0_distribution_bytes'] == 45
    (tmp_path / 'best_auc.pt').touch()
    (tmp_path / 'last.pt').touch()
    assert find_latest_checkpoint(str(tmp_path)) == str(tmp_path / 'last.pt')
