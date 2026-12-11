import argparse
import fcntl
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from federation.aggregation import AGGREGATORS
from models import DESIGNS, resolve_elnet_config
from utils.naming import normalize_design, run_name as make_run_name

def sh(cmd, env):
    print('\n$', ' '.join(map(str, cmd)), flush=True)
    subprocess.run(cmd, check=True, env=env, cwd=ROOT)

def main():
    ap = argparse.ArgumentParser(description='Preflight -> train (select on TUNE) -> MRNet valid test -> Rijeka test.')
    ap.add_argument('--config', required=True)
    ap.add_argument('--design', required=True, type=normalize_design, choices=sorted(DESIGNS))
    ap.add_argument('--aggregation', required=True, choices=sorted(AGGREGATORS))
    ap.add_argument('--split', required=True)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default=None)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--skip-audit', action='store_true')
    ap.add_argument('--no-skip-done', action='store_true')
    a = ap.parse_args()

    cfg_path = Path(a.config) if Path(a.config).is_absolute() else ROOT / a.config
    if cfg_path.stem != f'config_{a.split}' and not a.config.endswith('config.yaml'):
        raise ValueError(f'--split {a.split!r} does not match config file {cfg_path.name!r}')
    cfg = yaml.safe_load(cfg_path.read_text())
    name = make_run_name(a.split, a.design, a.aggregation, a.seed)
    cfg['model']['design'] = a.design
    resolve_elnet_config(cfg)
    cfg['federated']['aggregation'] = a.aggregation
    cfg['experiment'].update(seed=a.seed, run_name=name)
    if a.device:
        cfg['experiment']['device'] = a.device

    part = Path(cfg['paths']['partition_dir'])
    if not any((part / n).is_file() for n in ('partition_summary.json', 'med_split_summary.json')):
        sys.exit(f'[preflight] no partition summary in {part}')
    for t in cfg['experiment']['tasks']:
        for sp in ('train', 'valid'):
            f = Path(cfg['paths']['mrnet_root']) / f'{sp}-{t}.csv'
            if not f.is_file():
                sys.exit(f'[preflight] missing labels {f}')
    import torch
    dev = cfg['experiment'].get('device', 'cpu')
    if dev.startswith('cuda') and not torch.cuda.is_available():
        sys.exit(f'[preflight] {dev} requested but CUDA is unavailable')
    print(f'[preflight] torch={torch.__version__} device={dev} run={name}', flush=True)

    env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONPATH=str(ROOT))
    if not a.skip_audit:
        sh([sys.executable, 'scripts/split_audit.py', '--config', str(cfg_path)], env)

    res_root = Path(cfg['paths'].get('results_dir', './results'))
    res_root = res_root if res_root.is_absolute() else ROOT / res_root
    run_dir = res_root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    lock_dir = res_root / '.locks'
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock = open(lock_dir / f'{name}.lock', 'w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print(f'[skip] {name}: another process is running this run', flush=True)
        return

    resolved = run_dir / 'config.yaml'
    resolved.write_text(yaml.safe_dump(cfg, sort_keys=False))
    skip = not a.no_skip_done
    ckpt = Path(cfg['paths']['checkpoint_dir']) / name

    if skip and (run_dir / 'summary.json').is_file():
        print(f'[skip] {name}: training already finished', flush=True)
    else:
        if not a.resume and any(ckpt.glob('*.pt')):
            sys.exit(f'[preflight] {ckpt} has checkpoints from an unfinished run; use --resume or remove it')
        cmd = [sys.executable, '-u', 'scripts/train_baseline.py', '--config', str(resolved)]
        if not a.resume:
            cmd.append('--no-resume')
        sh(cmd, env)

    if skip and (run_dir / 'mrnet_valid' / 'mrnet_eval_summary.json').is_file():
        print(f'[skip] {name}: MRNet valid test already done', flush=True)
    else:
        sh([sys.executable, '-u', 'scripts/test_mrnet.py', '--config', str(resolved), '--run-name', name], env)

    if cfg['paths'].get('rijeka_root'):
        if skip and (run_dir / 'rijeka_eval' / 'rijeka_eval_summary.json').is_file():
            print(f'[skip] {name}: Rijeka test already done', flush=True)
        else:
            sh([sys.executable, '-u', 'scripts/test_rijeka.py', '--config', str(resolved), '--run-name', name], env)
    print('[complete] pipeline finished', flush=True)

if __name__ == '__main__':
    main()
