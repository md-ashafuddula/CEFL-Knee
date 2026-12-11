import argparse
import csv
import json
from pathlib import Path

import torch
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.naming import DESIGN_LABEL, normalize_design

RUNS = {
    'FFL-Knee': 'multilabel_c4_FFL-Knee_FedAvg_s42',
    'PFL-Knee': 'multilabel_c4_PFL-Knee_FedAvg_s42',
    'PFL-KLoRA': 'multilabel_c4_PFL-KLoRA_FedAvg_s42',
    'CEFL-Knee': 'multilabel_c4_CEFL-Knee_FedAvg_s42',
}
def publication_label(value):
    return DESIGN_LABEL.get(normalize_design(value), value)


LAYERS = {'conv1': 0, 'conv2': 3, 'conv3': 6, 'conv4': 8, 'conv5': 10}


def load(path):
    # Trusted checkpoints only; includes Python objects and RNG states.
    try:
        return torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:
        return torch.load(path, map_location='cpu')


def numeric_diff(a, b):
    keys = sorted(set(a) & set(b))
    sq, max_abs, n = 0., 0., 0
    for key in keys:
        x, y = a[key], b[key]
        if not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor) or x.shape != y.shape:
            continue
        delta = x.detach().double() - y.detach().double()
        sq += float((delta * delta).sum())
        max_abs = max(max_abs, float(delta.abs().max()) if delta.numel() else 0.)
        n += delta.numel()
    return {'l2': sq ** .5, 'max_abs': max_abs, 'n_parameters': n}


def lora_stats(state):
    out = {}
    for layer, index in LAYERS.items():
        pre = f'features.{index}.'
        ak, bk = pre + 'lora_A.weight', pre + 'lora_B.weight'
        if ak not in state or bk not in state:
            continue
        A, B = state[ak].float(), state[bk].float()
        # Composition is valid because A uses base spatial kernel and B is 1x1.
        effective = torch.einsum('or,rihw->oihw', B[:, :, 0, 0], A)
        r = A.shape[0]
        alpha = float(state.get('__lora_alpha', 2 * r))  # overwritten by caller below
        out[layer] = {'rank': r, 'effective_update_fro': float((effective * (alpha / r)).norm()),
                      'A_fro': float(A.norm()), 'B_fro': float(B.norm())}
    return out


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint-root', required=True)
    ap.add_argument('--output', default='analysis_outputs/checkpoints')
    ap.add_argument('--run-map', default=None, help='Optional JSON mapping of design -> directory name')
    args = ap.parse_args()
    root, dest = Path(args.checkpoint_root), Path(args.output)
    dest.mkdir(parents=True, exist_ok=True)
    runs = json.loads(Path(args.run_map).read_text()) if args.run_map else RUNS
    runs = {publication_label(k): v for k, v in runs.items()}
    rows, pairs, lora = [], [], []
    for design, run in runs.items():
        run_path = root / run
        for tag in ('best_auc', 'last'):
            file = run_path / (tag + '.pt')
            if not file.exists():
                print(f'[missing] {file}'); continue
            ck = load(file)
            cfg = ck.get('cfg', {})
            states = ck.get('per_client_weights') or {}
            r = {'design': design, 'checkpoint': tag, 'path': str(file),
                 'round_zero_indexed': ck.get('round'), 'selection_split': ck.get('selection_split'),
                 'selection_value': ck.get('metric_value'), 'aggregation': ck.get('aggregation'),
                 'design_code': cfg.get('model', {}).get('design'),
                 'rank': cfg.get('model', {}).get('lora', {}).get('rank'),
                 'alpha': cfg.get('model', {}).get('lora', {}).get('alpha'),
                 'clients': len(states), 'planes': ','.join(sorted({p for s in states.values() for p in s}))}
            rows.append(r)
            for plane in sorted({p for s in states.values() for p in s}):
                owners = [(cid, s[plane]) for cid, s in states.items() if plane in s]
                # Post-aggregation deployed states: expected identical shared weights.
                for i in range(len(owners)):
                    for j in range(i + 1, len(owners)):
                        d = numeric_diff(owners[i][1], owners[j][1])
                        pairs.append({'design': design, 'checkpoint': tag, 'plane': plane,
                                      'client_a': owners[i][0], 'client_b': owners[j][0], **d})
                for cid, state in owners:
                    alpha = float(cfg.get('model', {}).get('lora', {}).get('alpha', 64))
                    for layer, vals in lora_stats({**state, '__lora_alpha': alpha}).items():
                        lora.append({'design': design, 'checkpoint': tag, 'client': cid,
                                     'plane': plane, 'layer': layer, **vals})
            print(f'{design:13s} {tag:8s} round={ck.get("round")} clients={len(states)}')
    write_csv(dest / 'checkpoint_inventory.csv', rows)
    write_csv(dest / 'deployed_pairwise_distances.csv', pairs)
    write_csv(dest / 'lora_effective_update_norms.csv', lora)
    (dest / 'interpretation.txt').write_text(
        'Pairwise distances are for POST-AGGREGATION DEPLOYED CHECKPOINTS, NOT local training drift.\n'
        'best_auc and last may be from different rounds; their differences are not local pre-aggregation drift.\n'
        'LoRA update norms measure update size, not feature utility or generalization.\n'
        'Check checkpoint_inventory.csv design_code and rank against intended settings.\n')
    print('[saved]', dest.resolve())

if __name__ == '__main__':
    main()
