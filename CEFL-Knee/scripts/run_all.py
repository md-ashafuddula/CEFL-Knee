import argparse
import itertools
import os
import queue
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from utils.naming import normalize_design, AGG_LABEL, DESIGN_LABEL, SPLITS, run_name

def main():
    ap = argparse.ArgumentParser(description='Dynamic GPU queue: one job = (split, design, aggregation, seed).')
    ap.add_argument('--gpus', nargs='+', default=['0', '1', '2', '3'])
    ap.add_argument('--splits', nargs='+', default=list(SPLITS), choices=SPLITS)
    ap.add_argument('--designs', nargs='+', default=[d for d in DESIGN_LABEL if d != 'fedelnet'], type=normalize_design, choices=list(DESIGN_LABEL))
    ap.add_argument('--aggs', nargs='+', default=list(AGG_LABEL), choices=list(AGG_LABEL))
    ap.add_argument('--seeds', nargs='+', type=int, default=[42])
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()

    jobs = [(split, design, agg, seed) for seed, split, design, agg in
            itertools.product(a.seeds, a.splits, a.designs, a.aggs)]
    print(f'[run_all] {len(jobs)} jobs on GPUs {a.gpus}', flush=True)
    if a.dry_run:
        for split, design, agg, seed in jobs:
            print('  ', run_name(split, design, agg, seed))
        return

    os.makedirs(os.path.join(ROOT, 'log', 'runs'), exist_ok=True)
    q = queue.Queue()
    for j in jobs:
        q.put(j)
    failures = []

    def worker(gpu):
        while True:
            try:
                split, design, agg, seed = q.get_nowait()
            except queue.Empty:
                return
            name = run_name(split, design, agg, seed)
            cmd = [sys.executable, '-u', 'scripts/run_pipeline.py', '--config', f'config/config_{split}.yaml',
                   '--split', split, '--design', design, '--aggregation', agg, '--seed', str(seed),
                   '--device', f'cuda:{gpu}']
            if a.resume:
                cmd.append('--resume')
            print(f'[run_all] cuda:{gpu} START {name}', flush=True)
            t0 = time.time()
            with open(os.path.join(ROOT, 'log', 'runs', f'{name}.log'), 'a') as lf:
                rc = subprocess.call(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT)
            print(f'[run_all] cuda:{gpu} {"DONE" if rc == 0 else "FAIL"} {name} rc={rc} {(time.time() - t0) / 60:.0f} min', flush=True)
            if rc:
                failures.append(name)

    threads = [threading.Thread(target=worker, args=(g,)) for g in a.gpus]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f'[run_all] finished. failures: {failures or "none"}')
    if failures:
        sys.exit(1)

if __name__ == '__main__':
    main()
