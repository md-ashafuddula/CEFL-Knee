import re
from typing import Dict, Optional, Tuple

DESIGN_LABEL: Dict[str, str] = {'ffl_knee': 'FFL-Knee', 'pfl_knee': 'PFL-Knee', 'cefl_knee': 'CEFL-Knee', 'pfl_klora': 'PFL-KLoRA', 'fedelnet': 'FedELNet'}
AGG_LABEL: Dict[str, str] = {'fedavg': 'FedAvg', 'moon': 'MOON', 'fedprox': 'FedProx',
                             'scaffold': 'SCAFFOLD', 'fednova': 'FedNova', 'fedproto': 'FedProto'}
SPLITS: Tuple[str, ...] = ('multilabel_c4', 'multilabel_c2fp', 'multilabel_c6fp', 'multilabel_c2', 'medsplit', 'central')
SHARED_PARAMS: Dict[str, int] = {'ffl_knee': 2470467, 'pfl_knee': 2139779, 'cefl_knee': 326403, 'pfl_klora': 269059, 'fedelnet': 211379}

def normalize_design(design: str) -> str:
    return str(design).lower()

_RUN_RE = re.compile(
    r'^(?P<split>' + '|'.join(SPLITS) + r')_(?P<design>' + '|'.join(map(re.escape, DESIGN_LABEL.values())) + r')_'
    r'(?P<agg>' + '|'.join(AGG_LABEL.values()) + r')_s(?P<seed>\d+)$')
_INV_DESIGN = {v: k for k, v in DESIGN_LABEL.items()}
_INV_AGG = {v: k for k, v in AGG_LABEL.items()}

def run_name(split: str, design: str, agg: str, seed: int) -> str:
    return f'{split}_{DESIGN_LABEL[normalize_design(design)]}_{AGG_LABEL[agg]}_s{seed}'

def parse_run_name(name: str) -> Optional[Tuple[str, str, str, int]]:
    m = _RUN_RE.match(name)
    if not m:
        return None
    return m['split'], _INV_DESIGN[m['design']], _INV_AGG[m['agg']], int(m['seed'])
