import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from inspect_checkpoints import publication_label, resolve_run_directory, RUNS, load


def auc(y, p):
    # Exact pairwise ranking AUC with average ties via the project's existing evaluator.
    from training.evaluator import compute_auc
    y = np.asarray(y, dtype=int)
    if len(np.unique(y)) != 2:
        return float('nan')
    return float(compute_auc(np.asarray(p, dtype=float), y))


@torch.no_grad()
def predict(model, loader, task_index, device):
    model.eval()
    ids, labels, probs, features = [], [], [], []
    for x, y, _mask, meta in loader:
        x = x.to(device)
        # Exact same feature computation as CEFLKneeBackbone.forward, no dropout in eval.
        z = model.forward_features(x)
        logits = model.classifier(model.dropout(z))
        p = torch.sigmoid(logits[:, task_index]).cpu().numpy()
        for i, m in enumerate(meta):
            ids.append(str(m['case_id']))
            labels.append(int(y[i, task_index]))
            probs.append(float(p[i]))
            features.append(z[i].cpu().numpy())
    return {'ids': np.asarray(ids), 'labels': np.asarray(labels),
            'probs': np.asarray(probs), 'features': np.asarray(features)}


def shift_metric(internal, external):
    # Dimensionless centroid shift, normalized by internal feature dispersion.
    a, b = internal['features'], external['features']
    if len(a) < 2 or len(b) < 2:
        return float('nan')
    scale = np.sqrt(np.mean(np.sum((a - a.mean(axis=0)) ** 2, axis=1)))
    return float(np.linalg.norm(b.mean(axis=0) - a.mean(axis=0)) / max(scale, 1e-12))


def paired_bootstrap(rows, n_boot, seed):
    # Bootstrap by Rijeka EXAM, shared re-sampling across ALL designs and clients.
    # Stratified for both ACL classes to avoid undefined AUC samples.
    keys = sorted(rows)
    base = rows[keys[0]]
    ids = base['ids'].tolist(); y = base['labels']
    if len(set(ids)) != len(ids):
        raise RuntimeError('Duplicate external case IDs, cannot perform exam-level paired analysis.')
    by_key = {}
    for k in keys:
        r = rows[k]
        if len(set(r['ids'].tolist())) != len(r['ids']):
            raise RuntimeError(f'Duplicate IDs: {k}')
        d = {str(cid): (int(yy), float(p)) for cid, yy, p in zip(r['ids'], r['labels'], r['probs'])}
        if set(d) != set(ids):
            raise RuntimeError(f'External case IDs differ for {k}')
        if any(d[cid][0] != int(label) for cid, label in zip(ids, y)):
            raise RuntimeError(f'External labels differ for {k}')
        by_key[k] = np.asarray([d[cid][1] for cid in ids])
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if not len(pos) or not len(neg):
        raise RuntimeError('Both positive and negative ACL cases required.')
    rng = np.random.default_rng(seed)
    samples = np.empty((n_boot, len(keys)), dtype=float)
    for b in range(n_boot):
        ix = np.concatenate([rng.choice(pos, size=len(pos), replace=True),
                             rng.choice(neg, size=len(neg), replace=True)])
        for j, k in enumerate(keys):
            samples[b, j] = auc(y[ix], by_key[k][ix])
    return keys, y, by_key, samples


def save_csv(path, rows):
    if not rows: return
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader(); writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--project-root', default='.')
    ap.add_argument('--config', default='config/config_multilabel_c4.yaml')
    ap.add_argument('--checkpoint-root', required=True)
    ap.add_argument('--output', default='analysis_outputs/external')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--checkpoint', choices=['best_auc', 'last'], default='best_auc')
    ap.add_argument('--bootstrap', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--run-map', default=None, help='Optional JSON design->checkpoint folder mapping')
    ap.add_argument('--skip-tune', action='store_true')
    ap.add_argument('--ablate-conv2', action='store_true', help='Inference-only Conv2 LoRA branch removal in CEFL-Knee')
    args = ap.parse_args()
    project = Path(args.project_root).resolve()
    sys.path.insert(0, str(project))
    from data import RijekaPlaneDataset, MRNetPlaneDataset, mrnet_collate
    from training.final_eval import build_per_client_models

    cfg = yaml.safe_load((project / args.config).read_text())
    device = args.device
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable. Use --device cpu.')
    runs = json.loads(Path(args.run_map).read_text()) if args.run_map else RUNS
    from utils.naming import normalize_design
    runs = {publication_label(k): v for k, v in runs.items()}
    dest = Path(args.output); dest.mkdir(parents=True, exist_ok=True)
    tasks = list(cfg['experiment']['tasks']); ix = tasks.index('acl')
    data_cfg = cfg.get('data', {})
    # Same Rijeka loader and preprocessing used in scripts/test_rijeka.py.
    external = RijekaPlaneDataset(
        rijeka_root=cfg['paths']['rijeka_root'], plane='sagittal', task='acl', split='valid',
        target_slices=int(data_cfg.get('rijeka_target_slices', 32)),
        image_size=int(data_cfg.get('image_size', 256)), multi_label=True, tasks=tasks)
    if not len(external):
        raise RuntimeError('No readable external Rijeka valid exams.')
    loader = DataLoader(external, batch_size=1, shuffle=False, num_workers=0, collate_fn=mrnet_collate)
    details, individual, auc_rows, shift_rows = [], {}, [], []
    for design, name in runs.items():
        path = Path(args.checkpoint_root) / resolve_run_directory(args.checkpoint_root, design, name) / f'{args.checkpoint}.pt'
        if not path.is_file():
            raise FileNotFoundError(path)
        ck = load(path)
        own_cfg = ck.get('cfg') or dict(cfg)
        if list(own_cfg['experiment']['tasks']) != tasks:
            raise RuntimeError(f'Task order mismatch in {path}')
        expected = {'FFL-Knee':'ffl_knee', 'PFL-Knee':'pfl_knee',
                    'PFL-KLoRA':'pfl_klora', 'CEFL-Knee':'cefl_knee'}[design]
        if normalize_design(own_cfg['model']['design']) != expected:
            raise RuntimeError(f'{path}: expected model.design={expected}, actual={own_cfg["model"]["design"]}')
        print(f'[load] {design}: {path} (round={ck.get("round")})', flush=True)
        models = build_per_client_models(own_cfg, ck, device)
        for cid, planes in sorted(models.items()):
            if 'sagittal' not in planes: continue
            model = planes['sagittal']
            ext = predict(model, loader, ix, device)
            mask = ext['labels'] != -1
            ext = {k: val[mask] for k, val in ext.items()}
            key = f'{design}/{cid}'
            individual[key] = ext
            if args.ablate_conv2 and design == 'CEFL-Knee':
                # Diagnostic intervention at inference, NOT an independently trained ablation.
                block = model.features[3]
                original_b = block.lora_B.weight.detach().clone()
                with torch.no_grad(): block.lora_B.weight.zero_()
                ext_ablated = predict(model, loader, ix, device)
                with torch.no_grad(): block.lora_B.weight.copy_(original_b)
                ext_ablated = {k: arr[ext_ablated['labels'] != -1] for k, arr in ext_ablated.items()}
                individual[f'CEFL-Knee_noConv2/{cid}'] = ext_ablated
            val = auc(ext['labels'], ext['probs'])
            auc_rows.append({'design': design, 'client': cid, 'checkpoint': args.checkpoint,
                             'round': ck.get('round'), 'external_acl_auc': val,
                             'external_exams': len(ext['labels']), 'external_pos': int(sum(ext['labels']==1))})
            for case_id, y, p in zip(ext['ids'], ext['labels'], ext['probs']):
                details.append({'design': design, 'client': cid, 'case_id': str(case_id),
                                'acl_label': int(y), 'acl_prob': float(p), 'checkpoint': args.checkpoint})
            if not args.skip_tune:
                # Client-specific MRNet tune; used in checkpoint selection, NOT independent test.
                source = MRNetPlaneDataset(
                    partition_dir=own_cfg['paths']['partition_dir'], client_id=cid,
                    plane='sagittal', split='tune', client_available_planes=list(planes),
                    target_slices=int(data_cfg.get('mrnet_target_slices', 32)),
                    image_size=int(data_cfg.get('image_size', 256)), multi_label=True,
                    mrnet_root=own_cfg['paths']['mrnet_root'], tasks=tasks)
                source_loader = DataLoader(source, batch_size=1, shuffle=False,
                                           num_workers=0, collate_fn=mrnet_collate)
                train_domain = predict(model, source_loader, ix, device)
                train_mask = train_domain['labels'] != -1
                train_domain = {k: val[train_mask] for k, val in train_domain.items()}
                shift_rows.append({'design': design, 'client': cid,
                    'mrnet_tune_acl_auc': auc(train_domain['labels'], train_domain['probs']),
                    'rijeka_acl_auc': val,
                    'auc_gap_mrnet_tune_minus_rijeka': auc(train_domain['labels'], train_domain['probs']) - val,
                    'normalized_feature_centroid_shift': shift_metric(train_domain, ext),
                    'mrnet_tune_exams': len(train_domain['labels'])})
            print(f'  {key:25s} Rijeka ACL AUC={val:.4f}', flush=True)
            del model
        del models
        if device.startswith('cuda'): torch.cuda.empty_cache()
    keys, y, by_key, samples = paired_bootstrap(individual, args.bootstrap, args.seed)
    ci_rows = []
    for j, key in enumerate(keys):
        low, high = np.percentile(samples[:, j], [2.5, 97.5])
        ci_rows.append({'design_client': key, 'auc': auc(y, by_key[key]),
                        'ci95_low': float(low), 'ci95_high': float(high)})
    delta_rows = []
    # Paired comparisons use MATCHED CLIENT IDs, same Rijeka exams.
    for cid in sorted({k.rsplit('/', 1)[-1] for k in keys}):
        reference = f'CEFL-Knee/{cid}'
        if reference not in keys: continue
        ref_i = keys.index(reference)
        for design in ('FFL-Knee', 'PFL-Knee', 'PFL-KLoRA', 'CEFL-Knee_noConv2'):
            competitor = f'{design}/{cid}'
            if competitor not in keys: continue
            comp_i = keys.index(competitor)
            diffs = samples[:, ref_i] - samples[:, comp_i]
            point_delta = auc(y, by_key[reference]) - auc(y, by_key[competitor])
            low, high = np.percentile(diffs, [2.5, 97.5])
            delta_rows.append({'client': cid, 'comparison': f'CEFL-Knee minus {design}',
                               'auc_difference': float(point_delta),
                               'paired_ci95_low': float(low), 'paired_ci95_high': float(high)})
    save_csv(dest / 'rijeka_case_predictions.csv', details)
    save_csv(dest / 'rijeka_auc_by_client.csv', auc_rows)
    save_csv(dest / 'rijeka_auc_bootstrap_ci.csv', ci_rows)
    save_csv(dest / 'paired_auc_differences.csv', delta_rows)
    if shift_rows: save_csv(dest / 'mrnet_tune_vs_rijeka.csv', shift_rows)
    (dest / 'notes.txt').write_text(
        'All AUCs are sagittal-only ACL model outputs, not three-plane fused AUC.\n'
        'Rijeka valid is an unseen external set for MRNet C4. No external fitting is performed.\n'
        'MRNet tune was used for model selection; its AUC is NOT an independent test score.\n'
        'Paired stratified bootstrap resamples exams (positive and negative separately); CI is descriptive.\n'
        'A CI excluding zero is evidence of a difference, not proof of its mechanism.\n'
        'Normalized feature centroid shift is descriptive; feature spaces differ across designs.\n'
        'Check whether original reported numbers refer to per-client sagittal AUC or a different aggregation.\n')
    print('[saved]', dest.resolve())

if __name__ == '__main__':
    main()
