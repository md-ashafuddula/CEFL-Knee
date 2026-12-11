import argparse
import json
import os
import sys

import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from federation import FedServer
from federation.aggregation import AGGREGATORS
from models import DESIGNS, resolve_elnet_config
from utils import set_global_seed
from utils.naming import normalize_design
from visualization import plot_round_curve, plot_per_plane_curves

def main() -> None:
    ap = argparse.ArgumentParser(description='Federated training with model selection on the pooled TUNE split.')
    ap.add_argument('--config', required=True)
    ap.add_argument('--design', type=normalize_design, choices=sorted(DESIGNS), default=None)
    ap.add_argument('--aggregation', choices=sorted(AGGREGATORS), default=None)
    ap.add_argument('--run-name', default=None)
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--device', default=None)
    ap.add_argument('--num-rounds', type=int, default=None)
    ap.add_argument('--no-resume', action='store_true')
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    if args.design:
        cfg['model']['design'] = args.design
    if args.aggregation:
        cfg['federated']['aggregation'] = args.aggregation
    if args.run_name:
        cfg['experiment']['run_name'] = args.run_name
    if args.seed is not None:
        cfg['experiment']['seed'] = args.seed
    if args.device:
        cfg['experiment']['device'] = args.device
    if args.num_rounds is not None:
        cfg['federated']['num_rounds'] = args.num_rounds

    resolve_elnet_config(cfg)
    exp, fed, paths = cfg['experiment'], cfg['federated'], cfg['paths']
    set_global_seed(int(exp.get('seed', 42)))
    device = str(exp.get('device', 'cpu'))
    if device.startswith('cuda') and not torch.cuda.is_available():
        device = 'cpu'

    aggregation, design, run_name = fed['aggregation'], cfg['model']['design'], exp['run_name']
    run_dir = os.path.join(paths.get('results_dir', './results'), run_name)
    ckpt_dir = os.path.join(paths['checkpoint_dir'], run_name)
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    if not os.path.exists(os.path.join(paths['partition_dir'], 'partition_summary.json')) and \
            not os.path.exists(os.path.join(paths['partition_dir'], 'med_split_summary.json')):
        raise RuntimeError(f'No partition found in {paths["partition_dir"]}: run scripts/prepare_data.py or '
                           f'scripts/partition_med_split_mrnet_rijeka.py first.')

    print(f'[train_baseline] design={design} aggregation={aggregation} device={device} run_name={run_name}')
    if design == 'fedelnet':
        print('[FedELNet] random initialization; K=4; instance GroupNorm; spatial max; study-level dropout; full backbone sharing for weight-based aggregation; LoRA inactive', flush=True)
    server = FedServer(cfg, device=device, log_dir=run_dir)
    server.register_clients(paths['partition_dir'])
    history = server.run(checkpoint_dir=ckpt_dir, auto_resume=not args.no_resume)
    server.save_history(os.path.join(run_dir, 'history.json'))

    plot_round_curve(history, os.path.join(run_dir, 'mean_auc_curve.png'), metric_key='mean_auc',
                     title=f'{run_name}: mean TUNE AUC vs round')
    plot_per_plane_curves(history, os.path.join(run_dir, 'per_plane_curve.png'), metric_key='auc',
                          title=f'{run_name}: per-plane TUNE AUC')

    best_round = server.best_tracker.best_round
    best = next((r for r in history if r.get('round') == best_round), None)
    total_mb = sum(r['comm_bytes_round'] for r in history) / 1e6
    summary = {
        'run_name': run_name, 'design': design, 'aggregation': aggregation, 'tasks': list(exp['tasks']),
        'num_rounds': fed['num_rounds'], 'rounds_run': len(history), 'seed': exp.get('seed'),
        'selection_split': 'tune', 'selection_metric': server.best_tracker.metric_name,
        'best_round': best_round,
        'best_tune_mean_auc': best.get('mean_auc') if best else None,
        'best_tune_mean_loss': best.get('mean_loss') if best else None,
        'last_round_tune_mean_auc': history[-1].get('mean_auc') if history else None,
        'last_round_per_task_tune_auc': history[-1].get('per_task_mean_auc') if history else None,
        'total_comm_MB': total_mb,
        'avg_comm_mb_per_round': (total_mb / len(history)) if history else None,
    }
    with open(os.path.join(run_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2, default=float)
    print('Run summary:')
    print(json.dumps(summary, indent=2, default=float))

if __name__ == '__main__':
    main()
