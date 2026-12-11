import argparse
import csv
import glob
import json
import os
import statistics as st
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from utils.naming import AGG_LABEL, DESIGN_LABEL, SPLITS, parse_run_name

def jl(p):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return None

def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else None

def ms(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return '-'
    return f'{st.mean(xs):.3f}±{st.stdev(xs):.3f}' if len(xs) > 1 else f'{xs[0]:.3f}'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results-dir', default=os.path.join(ROOT, 'results'))
    ap.add_argument('--expect-seeds', type=int, default=3)
    ap.add_argument('--csv', default=None)
    a = ap.parse_args()

    keys = ('tune', 'vfuse', 'vacl', 'vbb', 'rbb', 'rfuse', 'mbr', 'tot', 'best')
    groups = {}
    for d in sorted(glob.glob(os.path.join(a.results_dir, '*_s[0-9]*'))):
        try:
            split, design, agg, seed = parse_run_name(os.path.basename(d))
        except Exception:
            continue
        s = jl(os.path.join(d, 'summary.json'))
        if not s:
            continue
        vr = jl(os.path.join(d, 'mrnet_valid', 'mrnet_eval_summary.json')) or {}
        rr = jl(os.path.join(d, 'rijeka_eval', 'rijeka_eval_summary.json')) or {}
        vf = vr.get('across_client_fusion') or {}
        sag_acl = {cid: (((pp.get('sagittal') or {}).get('per_task') or {}).get('acl') or {}).get('auc')
                   for cid, pp in (rr.get('per_client_per_plane') or {}).items()}
        if split == 'medsplit':
            sag_acl = {cid: v for cid, v in sag_acl.items() if cid == 'client_1'}
        g = groups.setdefault((split, design, agg), {k: [] for k in keys})
        g['tune'].append(s.get('best_tune_mean_auc'))
        g['vfuse'].append((vf.get('overall') or {}).get('mean'))
        g['vacl'].append(((vf.get('per_task') or {}).get('acl') or {}).get('mean'))
        g['vbb'].append(mean([c.get('mean_auc') for c in (vr.get('client_wise_mean_auc') or {}).values()]))
        g['rbb'].append(mean(list(sag_acl.values())))
        g['rfuse'].append(None if split == 'medsplit' else ((rr.get('across_client_fusion') or {}).get('overall') or {}).get('mean'))
        g['mbr'].append(s.get('avg_comm_mb_per_round'))
        g['tot'].append(s.get('total_comm_MB'))
        g['best'].append(s.get('best_round'))
    if not groups:
        print('no finished runs in', a.results_dir)
        return

    def fmt(x, w, p):
        return f'{x:{w}.{p}f}' if x is not None else f'{"-":>{w}}'

    order = lambda k: (SPLITS.index(k[0]), list(DESIGN_LABEL).index(k[1]), list(AGG_LABEL).index(k[2]))
    head_line = (f"{'split':14s} {'design':10s} {'method':9s} {'n':>3s} {'tune':>12s} {'valid fused':>12s} {'valid ACL fused':>15s} "
                 f"{'valid backbone':>14s} {'Rijeka ACL bb':>13s} {'Rijeka fused':>12s} {'MB/round':>9s} {'total MB':>9s} {'best rd':>7s}")
    print(head_line)
    print('-' * len(head_line))
    rows, incomplete = [], False
    for k in sorted(groups, key=order):
        split, design, agg = k
        g = groups[k]
        n = len(g['vfuse'])
        flag = '!' if n < a.expect_seeds else ' '
        incomplete = incomplete or n < a.expect_seeds
        print(f"{split:14s} {DESIGN_LABEL[design]:10s} {AGG_LABEL[agg]:9s} {n:2d}{flag} {ms(g['tune']):>12s} {ms(g['vfuse']):>12s} "
              f"{ms(g['vacl']):>15s} {ms(g['vbb']):>14s} {ms(g['rbb']):>13s} {ms(g['rfuse']):>12s} "
              f"{fmt(mean(g['mbr']), 9, 2)} {fmt(mean(g['tot']), 9, 0)} {fmt(mean(g['best']), 7, 1)}")
        rows.append(dict(split=split, design=DESIGN_LABEL[design], method=AGG_LABEL[agg], n=n,
                         **{x: mean(y) for x, y in g.items()}))
    print('\nvalid fused    : per-client logistic fusion of the 3 plane models, fitted on tune, scored on valid.')
    print('valid backbone : mean over clients of the single-plane backbone AUC (no fusion head).')
    print('Rijeka ACL bb  : sagittal single-plane ACL AUC. multilabel/c2: mean over clients, external site.')
    print('                 medsplit: client_1 only, held-out test of a participating site (not external).')
    print('Rijeka fused   : fusion with MRNet-tuned head; multilabel/c2 only.')
    print('std in "mean±sd" is across seeds. MB = decimal megabytes (1e6 bytes), modeled tensor payload, uplink + downlink.')
    if incomplete:
        print(f'! fewer than {a.expect_seeds} seeds finished for this row; do not report it as a {a.expect_seeds}-seed mean.')
    if a.csv:
        with open(a.csv, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == '__main__':
    main()
