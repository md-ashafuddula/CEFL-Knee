import argparse
import csv
import os

import torch

from common import add_run_args, build_model, load_runs, mrnet_valid_loader, predict, pretrained_model, rijeka_loader, task_auc
from models.cefl_knee import CONV_INDEX, LoRAConv2d

class Restorer:
    def __init__(self, model, pre_state):
        self.model = model
        self.pre = {k: v.to(next(model.parameters()).device) for k, v in pre_state.items()}
        self.lora = {i: (m, m.scale) for i, m in enumerate(model.features) if isinstance(m, LoRAConv2d)}
        self.full = {i: (m.weight.detach().clone(), m.bias.detach().clone()) for i, m in enumerate(model.features)
                     if isinstance(m, torch.nn.Conv2d) and not torch.equal(m.weight, self.pre[f'features.{i}.weight'])}

    def reset(self):
        for m, s in self.lora.values():
            m.scale = s
        with torch.no_grad():
            for i, (w, b) in self.full.items():
                self.model.features[i].weight.copy_(w)
                self.model.features[i].bias.copy_(b)

    @torch.no_grad()
    def interpolate(self, lam, layers=None):
        self.reset()
        for i, (m, s) in self.lora.items():
            if layers is None or i in layers:
                m.scale = s * lam
        for i, (w, b) in self.full.items():
            if layers is None or i in layers:
                w0, b0 = self.pre[f'features.{i}.weight'], self.pre[f'features.{i}.bias']
                self.model.features[i].weight.copy_(w0 + lam * (w - w0))
                self.model.features[i].bias.copy_(b0 + lam * (b - b0))

    def adapted_layers(self):
        return sorted(set(self.lora) | set(self.full))

def evaluate(model, loaders, tasks, device):
    out = {}
    for name, loader in loaders.items():
        lg, lb, _ = predict(model, loader, device)
        out[name] = task_auc(lg, lb, tasks)
    return out

def main():
    ap = argparse.ArgumentParser(description='Causal checks on saved checkpoints: scale the adaptation toward ImageNet and ablate one layer at a time.')
    add_run_args(ap)
    ap.add_argument('--lambdas', nargs='+', type=float, default=[0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5])
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    runs = load_runs(a)
    tasks = runs[0].tasks
    loaders = {'rijeka': rijeka_loader(runs[0]), 'mrnet_valid': mrnet_valid_loader(runs[0])}
    pre_state = {k: v.cpu() for k, v in pretrained_model(runs[0], 'cpu').state_dict().items()}
    names = {v: k for k, v in CONV_INDEX.items()}

    rows = []
    for run in runs:
        model = build_model(run, a.device)
        rs = Restorer(model, pre_state)
        print(f'\n{run.design}: adaptation scale (0 = ImageNet backbone, 1 = trained); classifier is always the trained one')
        for lam in a.lambdas:
            rs.interpolate(lam)
            r = evaluate(model, loaders, tasks, a.device)
            rows.append({'design': run.design, 'test': 'scale_all_layers', 'setting': lam, **{f'{k}_acl_auc': v for k, v in r.items()}})
            print(f'  scale {lam:4.2f}  Rijeka {r["rijeka"]:.4f}  MRNet-valid {r["mrnet_valid"]:.4f}')
        rs.reset()
        base = evaluate(model, loaders, tasks, a.device)
        print(f'  remove one layer\'s adaptation (change vs intact: Rijeka {base["rijeka"]:.4f}, MRNet-valid {base["mrnet_valid"]:.4f})')
        for i in rs.adapted_layers():
            rs.interpolate(0.0, layers={i})
            r = evaluate(model, loaders, tasks, a.device)
            rows.append({'design': run.design, 'test': 'remove_layer', 'setting': names[i],
                         **{f'{k}_acl_auc': v for k, v in r.items()},
                         **{f'{k}_delta': r[k] - base[k] for k in r}})
            print(f'    {names[i]:6s} Rijeka {r["rijeka"] - base["rijeka"]:+.4f}  MRNet-valid {r["mrnet_valid"] - base["mrnet_valid"]:+.4f}')
        rs.reset()
        del model

    keys = sorted({k for r in rows for k in r})
    with open(os.path.join(a.out_dir, 'interventions.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f'\nwrote {os.path.join(a.out_dir, "interventions.csv")}')

if __name__ == '__main__':
    main()
