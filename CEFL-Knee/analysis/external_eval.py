import argparse
import csv
import json
import os

import numpy as np

from common import (add_run_args, build_model, load_runs, mrnet_valid_loader, predict, pretrained_model, rijeka_loader,
                    task_arrays, task_auc)
from training.evaluator import compute_auc
from utils.naming import normalize_design

def stratified_resamples(y, n_boot, rng):
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    return [np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(n_boot)]

def boot_auc(s, y, idx):
    return np.array([compute_auc(s[i], y[i]) for i in idx])

def linear_cka(x, y):
    x, y = x - x.mean(0), y - y.mean(0)
    return float(np.linalg.norm(y.T @ x, 'fro') ** 2 / (np.linalg.norm(x.T @ x, 'fro') * np.linalg.norm(y.T @ y, 'fro')))

def mean_shift(a, b):
    pooled = np.concatenate([a, b])
    return float(np.linalg.norm(a.mean(0) - b.mean(0)) / np.sqrt(pooled.var(0).mean() + 1e-12))

def probe_auc(feats, y, folds=5, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    k = min(folds, int((y == 1).sum()), int((y == 0).sum()))
    if k < 2:
        return None
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    p = cross_val_predict(clf, feats, y, cv=StratifiedKFold(k, shuffle=True, random_state=seed), method='decision_function')
    return float(compute_auc(p, y))

def main():
    ap = argparse.ArgumentParser(description='Rijeka (external) vs MRNet-valid sagittal ACL: AUC with CIs, paired comparison, feature analysis.')
    add_run_args(ap)
    ap.add_argument('--reference', type=normalize_design, default='cefl_knee', help='design compared against all others')
    ap.add_argument('--boot', type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    runs = load_runs(a)
    tasks = runs[0].tasks
    rij_loader, val_loader = rijeka_loader(runs[0]), mrnet_valid_loader(runs[0])
    rng = np.random.default_rng(0)

    pre_model = pretrained_model(runs[0], a.device)
    _, rij_labels, pre_rij = predict(pre_model, rij_loader, a.device)
    _, val_labels, pre_val = predict(pre_model, val_loader, a.device)
    _, y_rij = task_arrays(np.zeros((len(rij_labels), len(tasks))), rij_labels, tasks)
    keep_rij = rij_labels[:, tasks.index('acl')] != -1
    print(f'Rijeka sagittal ACL: n={int(keep_rij.sum())} positives={int((y_rij == 1).sum())} negatives={int((y_rij == 0).sum())}')
    idx = stratified_resamples(y_rij, a.boot, rng)

    scores, rows = {}, []
    for run in runs:
        model = build_model(run, a.device)
        lr, lab_r, fr = predict(model, rij_loader, a.device)
        lv, lab_v, fv = predict(model, val_loader, a.device)
        s_r, y_r = task_arrays(lr, lab_r, tasks)
        scores[run.design] = s_r
        boots = boot_auc(s_r, y_r, idx)
        row = {
            'design': run.design,
            'rijeka_acl_auc': compute_auc(s_r, y_r),
            'rijeka_ci_low': float(np.percentile(boots, 2.5)), 'rijeka_ci_high': float(np.percentile(boots, 97.5)),
            'mrnet_valid_acl_auc': task_auc(lv, lab_v, tasks),
            'feat_shift_mrnet_vs_rijeka': mean_shift(fv, fr),
            'cka_to_pretrained_rijeka': linear_cka(fr[keep_rij], pre_rij[keep_rij]),
            'cka_to_pretrained_mrnet': linear_cka(fv, pre_val),
            'linear_probe_auc_rijeka': probe_auc(fr[keep_rij], y_rij),
        }
        row['gap_mrnet_minus_rijeka'] = row['mrnet_valid_acl_auc'] - row['rijeka_acl_auc']
        rows.append(row)

    row = {'design': 'pretrained_features', 'feat_shift_mrnet_vs_rijeka': mean_shift(pre_val, pre_rij),
           'linear_probe_auc_rijeka': probe_auc(pre_rij[keep_rij], y_rij)}
    pre_row = row

    print('\nACL AUC (sagittal backbone) with 95% stratified bootstrap CI on Rijeka')
    for r in rows:
        print(f'  {r["design"]:11s} Rijeka {r["rijeka_acl_auc"]:.4f} [{r["rijeka_ci_low"]:.4f}, {r["rijeka_ci_high"]:.4f}]'
              f'   MRNet-valid {r["mrnet_valid_acl_auc"]:.4f}   gap {r["gap_mrnet_minus_rijeka"]:+.4f}')

    ref = a.reference
    paired = []
    if ref in scores:
        print(f'\nPaired bootstrap on the same Rijeka cases: AUC({ref}) minus AUC(other)')
        ref_boot = boot_auc(scores[ref], y_rij, idx)
        for d, s in scores.items():
            if d == ref:
                continue
            diff = ref_boot - boot_auc(s, y_rij, idx)
            p = float(2 * min((diff <= 0).mean(), (diff >= 0).mean()))
            paired.append({'reference': ref, 'other': d, 'mean_diff': float(diff.mean()),
                           'ci_low': float(np.percentile(diff, 2.5)), 'ci_high': float(np.percentile(diff, 97.5)), 'p_two_sided': p})
            print(f'  vs {d:11s} diff {diff.mean():+.4f} [{np.percentile(diff, 2.5):+.4f}, {np.percentile(diff, 97.5):+.4f}]  p~{p:.3f}')

    print('\nFeature analysis (256-d volume feature, sagittal)')
    print('  shift = standardized distance between MRNet-valid and Rijeka feature means (lower = smaller domain gap)')
    print('  CKA   = similarity to ImageNet features (1 = unchanged)   probe = 5-fold linear-probe ACL AUC on Rijeka features')
    for r in rows + [pre_row]:
        cka = r.get('cka_to_pretrained_rijeka')
        probe = r.get('linear_probe_auc_rijeka')
        print(f'  {r["design"]:19s} shift {r["feat_shift_mrnet_vs_rijeka"]:.3f}'
              f'  CKA(Rijeka) {("%.3f" % cka) if cka is not None else "  -  "}'
              f'  probe {("%.4f" % probe) if probe is not None else "N/A"}')

    keys = sorted({k for r in rows + [pre_row] for k in r})
    with open(os.path.join(a.out_dir, 'external_eval.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows + [pre_row])
    json.dump({'rijeka_n': int(keep_rij.sum()), 'rijeka_pos': int((y_rij == 1).sum()), 'paired': paired},
              open(os.path.join(a.out_dir, 'external_eval_paired.json'), 'w'), indent=2)
    print(f'\nwrote results to {a.out_dir}')

if __name__ == '__main__':
    main()
