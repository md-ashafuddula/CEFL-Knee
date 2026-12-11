import argparse
import json
import os
import sys

import torch
import yaml
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data import RijekaPlaneDataset, mrnet_collate
from training.final_eval import (
    resolve_checkpoint, build_per_client_models, eval_clients_per_plane,
    plane_macro, client_wise_mean, fused_per_client,
)
from utils import set_global_seed, get_logger, load_checkpoint, aggregate_across_clients, log_across_client_summary

def main() -> None:
    ap = argparse.ArgumentParser(description='Final test of a selected checkpoint on the Rijeka valid split (sagittal).')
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
    out_dir = os.path.join(paths.get('results_dir', './results'), args.run_name, 'rijeka_eval')
    os.makedirs(out_dir, exist_ok=True)
    logger = get_logger('test_rijeka', log_dir=out_dir, verbose=True)

    ckpt_path = resolve_checkpoint(cfg, args.run_name, args.checkpoint)
    logger.info(f'Loading checkpoint: {ckpt_path}')
    ckpt = load_checkpoint(ckpt_path, map_location=device)
    models = build_per_client_models(cfg, ckpt, device)
    logger.info(f'Loaded {len(models)} clients from checkpoint')

    logger.info('Building Rijeka loaders...')
    ds = RijekaPlaneDataset(
        rijeka_root=paths['rijeka_root'], plane='sagittal', task=cfg['experiment'].get('task', 'acl'), split='valid',
        target_slices=int(data_cfg.get('rijeka_target_slices', 32)), image_size=int(data_cfg.get('image_size', 256)),
        multi_label=True, tasks=tasks,
    )
    if len(ds) == 0:
        logger.warning('Rijeka valid set is empty or unreadable - nothing to evaluate.')
        return
    logger.info(f'  rijeka[sagittal]: {len(ds)} cases')
    loaders = {'sagittal': DataLoader(ds, batch_size=1, shuffle=False,
                                      num_workers=int(data_cfg.get('num_workers', 0)), collate_fn=mrnet_collate)}

    logger.info('Evaluating each client on Rijeka per plane (no adaptation)...')
    per_client_per_plane = eval_clients_per_plane(models, loaders, tasks, device, logger)
    per_plane_macro = plane_macro(per_client_per_plane, tasks)
    client_wise = client_wise_mean(per_client_per_plane, tasks, logger)
    reshaped = {cid: {'mean': {'auc': d.get('mean_auc')}, **{t: {'auc': (d.get('per_task_auc') or {}).get(t)} for t in tasks}}
                for cid, d in client_wise.items()}
    across_perplane = aggregate_across_clients(reshaped, tasks, auc_key='auc', mean_key='mean')
    logger.info('')
    log_across_client_summary(logger, 'Rijeka external (per-plane, non-fused) — across-client summary', across_perplane, tasks)
    per_client_fusion, across = fused_per_client(
        cfg, models, loaders, tasks, device, logger, 'Rijeka external',
        'PER-CLIENT RIJEKA FUSION (every client with >=2 MRNet planes)', 'rijeka_valid',
        'fewer than 2 planes or no sagittal -- fusion against Rijeka is a no-op here, skipped.', require_sagittal=True)

    summary = {
        'run_name': args.run_name,
        'checkpoint': ckpt_path,
        'per_client_per_plane': per_client_per_plane,
        'per_plane_macro': per_plane_macro,
        'client_wise_mean_auc': client_wise,
        'per_client_fusion': per_client_fusion,
        'across_client_fusion': across,
    }
    path = os.path.join(out_dir, 'rijeka_eval_summary.json')
    with open(path, 'w') as f:
        json.dump(summary, f, indent=2, default=float)
    logger.info(f'Wrote {path}')

if __name__ == '__main__':
    main()
