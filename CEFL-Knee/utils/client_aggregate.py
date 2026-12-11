from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

def _finite(x: Any) -> Optional[float]:
    if x is None:
        return None
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return None
    if math.isnan(xf) or math.isinf(xf):
        return None
    return xf

def _mean_sd(values: List[float]) -> Dict[str, Any]:
    n = len(values)
    if n == 0:
        return {'mean': None, 'sd': None, 'n': 0}
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / n
    return {'mean': mean, 'sd': math.sqrt(var), 'n': n}

def aggregate_across_clients(
    per_client: Dict[str, Dict[str, Any]],
    tasks: List[str],
    auc_key: str = 'auc',
    mean_key: str = 'mean',
) -> Dict[str, Any]:
    client_ids = list(per_client.keys())

    overall_vals: List[float] = []
    for cid in client_ids:
        entry = per_client[cid]
        v = None
        if isinstance(entry.get(mean_key), dict):
            v = _finite(entry[mean_key].get(auc_key))
        else:
            v = _finite(entry.get(mean_key))
        if v is not None:
            overall_vals.append(v)

    per_task_stats: Dict[str, Any] = {}
    for t in tasks:
        vals: List[float] = []
        for cid in client_ids:
            entry = per_client[cid]
            te = entry.get(t)
            v = _finite(te.get(auc_key)) if isinstance(te, dict) else _finite(te)
            if v is not None:
                vals.append(v)
        per_task_stats[t] = _mean_sd(vals)

    return {
        'n_clients': len(client_ids),
        'overall': _mean_sd(overall_vals),
        'per_task': per_task_stats,
        'clients': client_ids,
    }

def format_mean_sd(stat: Dict[str, Any], fmt: str = '{:.4f}') -> str:
    if not stat or stat.get('mean') is None or stat.get('n', 0) == 0:
        return 'N/A'
    mean = fmt.format(stat['mean'])
    sd = fmt.format(stat['sd']) if stat.get('sd') is not None else '?'
    return f'{mean} +/- {sd} (n={stat["n"]})'

def log_across_client_summary(
    logger: Any,
    title: str,
    agg: Dict[str, Any],
    tasks: List[str],
) -> None:
    logger.info('-' * 60)
    logger.info(f'{title} (Mean +/- SD across {agg.get("n_clients", 0)} clients)')
    logger.info('-' * 60)
    logger.info(f'  Avg AUC   = {format_mean_sd(agg.get("overall", {}))}')
    for t in tasks:
        logger.info(f'  {t:<9}= {format_mean_sd(agg.get("per_task", {}).get(t, {}))}')
