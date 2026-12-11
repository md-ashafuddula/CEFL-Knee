import argparse
import os
import sys

import yaml

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT in sys.path:
    sys.path.remove(_ROOT)
sys.path.insert(0, _ROOT)
for _mod in list(sys.modules.keys()):
    if _mod == "data" or _mod.startswith("data."):
        del sys.modules[_mod]

from data.partition_med_split_mrnet_rijeka import partition_med_split_mrnet_rijeka

def main() -> None:
    parser = argparse.ArgumentParser(description='Design 4: natural MRNet-vs-Rijeka 2-client split.')
    parser.add_argument('--config', type=str, default='config/config_medsplit.yaml')
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    paths_cfg = cfg.get('paths', {})
    exp_cfg = cfg.get('experiment', {})
    data_cfg = cfg.get('data', {})

    mrnet_root = paths_cfg['mrnet_root']
    rijeka_root = paths_cfg['rijeka_root']
    partition_dir = paths_cfg['partition_dir']
    os.makedirs(partition_dir, exist_ok=True)

    task = str(exp_cfg.get('task', 'acl'))
    seed = int(exp_cfg.get('seed', 42))
    use_synth = bool(data_cfg.get('use_synthetic_planes_for_rijeka', False))
    train_tune_ratio = float(data_cfg.get('mrnet_train_tune_split', 0.85))
    target_slices = int(data_cfg.get('mrnet_target_slices', 32))
    image_size = int(data_cfg.get('image_size', 256))

    partition_med_split_mrnet_rijeka(
        mrnet_root=mrnet_root, rijeka_root=rijeka_root, partition_dir=partition_dir,
        use_synthetic_planes_for_rijeka=use_synth, seed=seed, task=task,
        train_tune_ratio=train_tune_ratio, target_slices=target_slices, image_size=image_size,
    )

    print('NOTE: set federated.client_plane_config in config/config_medsplit.yaml to:')
    print("  client_0: ['axial', 'coronal', 'sagittal']")
    if use_synth:
        print("  client_1: ['axial', 'coronal', 'sagittal']")
    else:
        print("  client_1: ['sagittal']")
    print(f'med_split partition complete. partition_dir={partition_dir}')

if __name__ == '__main__':
    main()
