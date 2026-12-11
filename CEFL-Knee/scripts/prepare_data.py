import argparse
import json
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data import partition_mrnet_cases, build_manifests, load_manifest
from utils import set_global_seed, get_logger, log_client_summary

def main() -> None:
    ap = argparse.ArgumentParser(description='Partition MRNet train cases across clients and write per-(client, plane) manifests.')
    ap.add_argument('--config', required=True)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    set_global_seed(int(cfg['experiment'].get('seed', 42)))
    partition_dir, mrnet_root = cfg['paths']['partition_dir'], cfg['paths']['mrnet_root']
    os.makedirs(partition_dir, exist_ok=True)
    logger = get_logger('prepare_data', log_dir=os.path.join(partition_dir, 'logs'), verbose=True)

    if os.path.exists(os.path.join(partition_dir, 'partition_summary.json')) and not args.force:
        logger.info(f'Partition already exists at {partition_dir}. Use --force to rebuild.')
        return

    fed_cfg, exp_cfg, data_cfg = cfg['federated'], cfg['experiment'], cfg.get('data', {})
    seed = int(exp_cfg.get('seed', 42))
    client_cases, labels = partition_mrnet_cases(
        mrnet_root=mrnet_root, num_clients=int(fed_cfg['num_clients']), task=str(exp_cfg.get('task', 'acl')),
        strategy=str(exp_cfg.get('split_strategy', 'iid')), seed=seed,
        dirichlet_alpha=float(exp_cfg.get('dirichlet_alpha', 1.0)),
    )
    logger.info(f'per-client case counts: {[len(c) for c in client_cases]}')
    build_manifests(
        partition_dir=partition_dir, mrnet_root=mrnet_root, client_plane_config=dict(fed_cfg['client_plane_config']),
        client_cases=client_cases, labels=labels, task=str(exp_cfg.get('task', 'acl')),
        train_tune_ratio=float(data_cfg.get('mrnet_train_tune_split', 0.85)), seed=seed,
    )

    plane_config = fed_cfg['client_plane_config']
    counts = {cid: {p: {'train': len(load_manifest(partition_dir, cid, p, 'train')),
                        'tune': len(load_manifest(partition_dir, cid, p, 'tune'))} for p in planes}
              for cid, planes in plane_config.items()}
    log_client_summary(logger, plane_config, counts, client_aug=None)
    with open(os.path.join(partition_dir, 'prepare_data_summary.json'), 'w') as f:
        json.dump({'client_counts': counts}, f, indent=2)
    logger.info('prepare_data complete.')

if __name__ == '__main__':
    main()
