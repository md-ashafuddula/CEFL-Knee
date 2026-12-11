from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = ('MRNetGlobalValidDataset', "split='valid'", 'split="valid"', 'build_valid_loaders')

def _key(e):
    return (str(e.get('source', 'mrnet')), str(e['case_id'])) if e.get('kind', 'original') == 'original' else None

def static_check() -> list:
    bad = []
    for sub in ('training', 'federation'):
        for f in (ROOT / sub).rglob('*.py'):
            txt = f.read_text()
            for tok in FORBIDDEN:
                if tok in txt:
                    bad.append(f'{f.relative_to(ROOT)} references {tok!r}')
    return bad

def audit(cfg: dict) -> int:
    errs, part = [], Path(cfg['paths']['partition_dir'])
    seen = {}
    for cid, planes in cfg['federated']['client_plane_config'].items():
        for plane in planes:
            sets = {}
            for split in ('train', 'tune'):
                m = part / cid / plane / f'{split}_manifest.json'
                if not m.is_file():
                    errs.append(f'missing {m}'); continue
                entries = json.loads(m.read_text())
                sets[split] = {_key(e) for e in entries if _key(e)}
                for e in entries:
                    src = str(e.get('src_volume_path', ''))
                    if re.search(r'(^|/)valid(/|$)', src):
                        errs.append(f'{cid}/{plane}/{split}: entry points into valid: {src}')
                print(f'[audit] {cid}/{plane}/{split}: {len(entries)} entries')
            if len(sets) == 2 and sets['train'] & sets['tune']:
                errs.append(f'{cid}/{plane}: train∩tune = {len(sets["train"] & sets["tune"])} cases')
            for split, ks in sets.items():
                for k in ks:
                    o = seen.setdefault((plane, k), cid)
                    if o != cid:
                        errs.append(f'{plane}: case {k} appears in {o} and {cid}')
    errs += static_check()
    for e in errs:
        print('[audit][FAIL]', e)
    print('[audit] PASSED' if not errs else f'[audit] {len(errs)} violation(s)')
    return 1 if errs else 0

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--static-only', action='store_true')
    a = ap.parse_args()
    if a.static_only:
        b = static_check(); print('\n'.join(b) or '[audit] static OK'); sys.exit(1 if b else 0)
    sys.exit(audit(yaml.safe_load(open(a.config))))
