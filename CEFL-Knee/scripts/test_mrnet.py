import argparse
import json
import os
import sys

import torch
import yaml
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data import MRNetGlobalValidDataset, mrnet_collate, PLANES
from training.final_eval import (
    resolve_checkpoint, build_per_client_models, eval_clients_per_plane,
    plane_macro, client_wise_mean, fused_per_client,
)
from utils import set_global_seed, get_logger, load_checkpoint

def main() -> None:
    ap = argparse.ArgumentParser(description='Final test of a selected checkpoint on the official MRNet valid split.')
    ap.add_argument('--config', required=True)
    ap.add_argument('--run-name', required=True)
    ap.add_argument('--checkpoint', default=None)
    ap.add_argument('--device', default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    set_global_seed(int(cfg['experiment'].get('seed', 42)))
    device = args.device or cfg['experiment'].get('device', 'cpu')
    if device.startswith('cuda') and not torch.cuda.is_available():
        device = 'cpu'

    paths, data_cfg = cfg['paths'], cfg.get('data', {})
    tasks = list(cfg['experiment']['tasks'])
    out_dir = os.path.join(paths.get('results_dir', './results'), args.run_name, 'mrnet_valid')
    os.makedirs(out_dir, exist_ok=True)
    logger = get_logger('test_mrnet', log_dir=out_dir, verbose=True)

    ckpt_path = resolve_checkpoint(cfg, args.run_name, args.checkpoint)
    logger.info(f'Loading checkpoint: {ckpt_path}')
    ckpt = load_checkpoint(ckpt_path, map_location=device)
    models = build_per_client_models(cfg, ckpt, device)
    logger.info(f'Loaded models for {len(models)} clients')

    loaders = {}
    for plane in PLANES:
        ds = MRNetGlobalValidDataset(
            mrnet_root=paths['mrnet_root'], plane=plane, task=cfg['experiment'].get('task', 'acl'),
            target_slices=int(data_cfg.get('mrnet_target_slices', 32)), image_size=int(data_cfg.get('image_size', 256)),
            multi_label=True, tasks=tasks,
        )
        loaders[plane] = DataLoader(ds, batch_size=1, shuffle=False,
                                    num_workers=int(data_cfg.get('num_workers', 0)), collate_fn=mrnet_collate)
        logger.info(f'  valid[{plane}]: {len(ds)} cases')

    logger.info('Evaluating each client on each valid plane...')
    per_client_per_plane = eval_clients_per_plane(models, loaders, tasks, device, logger)
    per_plane_macro = plane_macro(per_client_per_plane, tasks)
    client_wise = client_wise_mean(per_client_per_plane, tasks, logger)
    per_client_fusion, across = fused_per_client(
        cfg, models, loaders, tasks, device, logger, 'MRNet internal',
        'PER-CLIENT FUSION (every client with >=2 planes, not just full-plane ones)', 'mrnet_valid',
        'fewer than 2 planes -- fusion is a no-op here, skipped.')

    summary = {
        'run_name': args.run_name,
        'protocol': {
            'checkpoint_selected_on': ckpt.get('selection_split'),
            'checkpoint_round': ckpt.get('round'),
            'checkpoint_selection_metric': ckpt.get('metric_name'),
            'checkpoint_selection_value': ckpt.get('metric_value'),
            'final_test_split': 'valid',
            'fusion_fitted_on': 'tune',
        },
        'checkpoint': ckpt_path,
        'per_client_per_plane': per_client_per_plane,
        'per_plane_macro': per_plane_macro,
        'client_wise_mean_auc': client_wise,
        'per_client_fusion': per_client_fusion,
        'across_client_fusion': across,
    }
    path = os.path.join(out_dir, 'mrnet_eval_summary.json')
    with open(path, 'w') as f:
        json.dump(summary, f, indent=2, default=float)
    logger.info(f'Wrote {path}')

if __name__ == '__main__':
    main()
