import argparse
import csv
import json
import os

import torch

from common import ROOT, add_run_args, client_plane_state, load_runs, pretrained_model
from models.cefl_knee import CONV_INDEX

def client_spread(run, plane):
    ref = None
    worst = 0.0
    for cid, planes in sorted(run.ckpt['per_client_weights'].items()):
        if plane not in planes:
            continue
        if ref is None:
            ref = planes[plane]
            continue
        for k, v in planes[plane].items():
            worst = max(worst, float((v.float() - ref[k].float()).abs().max()))
    return worst

def layer_changes(run, pre_state, plane):
    state = client_plane_state(run, plane)
    lora = run.cfg['model'].get('lora', {}) or {}
    scale = float(lora.get('alpha', 64.0)) / float(lora.get('rank', 32))
    rows = []
    for name, idx in CONV_INDEX.items():
        w0 = pre_state[f'features.{idx}.weight'].float()
        if f'features.{idx}.lora_A.weight' in state:
            A = state[f'features.{idx}.lora_A.weight'].float()
            B = state[f'features.{idx}.lora_B.weight'].float()[:, :, 0, 0]
            dw = scale * torch.einsum('or,rikl->oikl', B, A)
            base_gap = float((state[f'features.{idx}.base.weight'].float() - w0).abs().max())
            kind = 'lora'
        else:
            dw = state[f'features.{idx}.weight'].float() - w0
            base_gap = None
            kind = 'full' if float(dw.abs().max()) > 0 else 'frozen'
        rows.append({'design': run.design, 'plane': plane, 'layer': name, 'kind': kind,
                     'rel_change': float(dw.norm() / w0.norm()), 'delta_norm': float(dw.norm()),
                     'base_vs_pretrained_maxdiff': base_gap})
    return rows

def drift_summary(run, results_root):
    path = os.path.join(results_root, run.name, 'history.json')
    if not os.path.isfile(path):
        return None
    h = json.load(open(path))
    rounds = h['rounds'] if isinstance(h, dict) else h
    best = (h.get('best') or {}).get('round') if isinstance(h, dict) else None
    rms = [r['mean_weight_drift_rms_trainable'] for r in rounds if r.get('mean_weight_drift_rms_trainable') is not None]
    l2 = [r['mean_weight_drift_l2'] for r in rounds if r.get('mean_weight_drift_l2') is not None]
    at_best = next((r for r in rounds if r['round'] == best), None)
    return {'design': run.design, 'rounds': len(rounds), 'best_round': best,
            'drift_rms_mean': sum(rms) / len(rms) if rms else None,
            'drift_rms_at_best': at_best.get('mean_weight_drift_rms_trainable') if at_best else None,
            'drift_l2_mean': sum(l2) / len(l2) if l2 else None,
            'drift_l2_at_best': at_best.get('mean_weight_drift_l2') if at_best else None}

def write_csv(path, rows):
    if not rows:
        return
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def main():
    ap = argparse.ArgumentParser(description='Weight change vs ImageNet, client agreement and per-round drift.')
    add_run_args(ap)
    ap.add_argument('--results-root', default=os.path.join(ROOT, 'results'))
    ap.add_argument('--planes', nargs='+', default=['axial', 'coronal', 'sagittal'])
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    runs = load_runs(a)
    pre = {k: v.cpu() for k, v in pretrained_model(runs[0], 'cpu').state_dict().items()}

    layers, drifts = [], []
    print('\nClient agreement (max |weight difference| between clients holding the same plane; 0 means one shared model)')
    for run in runs:
        for plane in a.planes:
            try:
                print(f'  {run.design:11s} {plane:9s} {client_spread(run, plane):.3e}')
                layers += layer_changes(run, pre, plane)
            except KeyError:
                continue
        d = drift_summary(run, a.results_root)
        if d:
            drifts.append(d)

    print('\nRelative change of each conv layer vs ImageNet: ||dW|| / ||W0||  (LoRA: effective dW = scale * B*A)')
    for plane in a.planes:
        sel = [r for r in layers if r['plane'] == plane]
        if not sel:
            continue
        print(f'  [{plane}]')
        print('  ' + 'design'.ljust(12) + ''.join(n.rjust(10) for n in CONV_INDEX))
        for design in dict.fromkeys(r['design'] for r in sel):
            vals = {r['layer']: r for r in sel if r['design'] == design}
            print('  ' + design.ljust(12) + ''.join((f'{vals[n]["rel_change"]:.4f}' if vals[n]['kind'] != 'frozen' else 'frozen').rjust(10) for n in CONV_INDEX))
    gaps = [r for r in layers if r['kind'] == 'lora' and r['base_vs_pretrained_maxdiff'] is not None]
    if gaps:
        print(f'\nFrozen base vs ImageNet inside LoRA layers, max |diff| = {max(r["base_vs_pretrained_maxdiff"] for r in gaps):.3e}')

    if drifts:
        print('\nPer-round local drift from history.json (mean over clients; RMS is per trainable parameter and comparable across designs)')
        for d in drifts:
            print(f'  {d["design"]:11s} rounds={d["rounds"]:3d} best={d["best_round"]}  rms mean={d["drift_rms_mean"]:.3e} at best={d["drift_rms_at_best"]:.3e}'
                  f'  l2 mean={d["drift_l2_mean"]:.3e}')
    write_csv(os.path.join(a.out_dir, 'layer_changes.csv'), layers)
    write_csv(os.path.join(a.out_dir, 'drift.csv'), drifts)
    print(f'\nwrote CSVs to {a.out_dir}')

if __name__ == '__main__':
    main()
