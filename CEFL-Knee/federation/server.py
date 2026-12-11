import copy
import json
import os
import random
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from data import PLANES
from federation.aggregation import build_aggregator
from federation.client import FedClient
from utils import (
    BestMetricTracker, CommCostTracker, find_latest_checkpoint, get_logger,
    load_checkpoint, load_state_checked, save_best_checkpoint, state_dict_bytes,
)
from utils.comm_cost import BYTES_PER_COUNT

def _to_device(obj: Any, device: str) -> Any:
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: _to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_device(v, device) for v in obj)
    return obj

class FedServer:
    def __init__(self, cfg: dict, device: str = 'cpu', log_dir: Optional[str] = None) -> None:
        self.cfg = cfg
        self.device = device
        self.log_dir = log_dir
        self.logger = get_logger('FedServer', log_dir=log_dir, verbose=cfg.get('logging', {}).get('verbose', True))

        self.tasks = list(cfg['experiment']['tasks'])
        fed_cfg = cfg['federated']
        self.num_rounds = int(fed_cfg.get('num_rounds', 10))
        self.aggregation_name = fed_cfg.get('aggregation', 'fedavg')
        self.client_plane_config: Dict[str, List[str]] = dict(fed_cfg['client_plane_config'])

        self.comm_tracker = CommCostTracker()
        self.aggregator = build_aggregator(self.aggregation_name, cfg)
        self.clients: Dict[str, FedClient] = {}

        metric = str(cfg.get('logging', {}).get('save_best_metric', 'auc')).lower()
        if metric not in {'auc', 'loss'}:
            raise ValueError(f"logging.save_best_metric must be 'auc' or 'loss', got {metric!r}")
        self.save_best_metric = metric
        self.best_tracker = BestMetricTracker(metric_name=metric, mode='min' if metric == 'loss' else 'max')
        self._round_history: List[Dict[str, Any]] = []
        self._eval_models: Dict[str, torch.nn.Module] = {}
        self._last_deployed: Dict[str, Dict[str, Dict[str, torch.Tensor]]] = {}

    def register_clients(self, partition_dir: str) -> None:
        for cid, planes in self.client_plane_config.items():
            client = FedClient(cid, list(planes), partition_dir, self.cfg, self.device)
            client.build()
            self.clients[cid] = client
            self.logger.info(f'registered {cid} planes={planes} train={ {p: client.num_train_samples(p) for p in planes} } '
                             f'tune={ {p: client.num_tune_samples(p) for p in planes} }')
        self._configure_sharing()

    def _configure_sharing(self) -> None:
        logged = False
        for plane in PLANES:
            owners = [c for c in self.clients.values() if plane in c.models]
            if not owners:
                continue
            keys = owners[0].models[plane].shared_keys()
            if any(c.models[plane].shared_keys() != keys for c in owners[1:]):
                raise RuntimeError(f'clients disagree on the shared parameter set of plane {plane}')
            self.aggregator.set_shared_keys(plane, keys)
            if hasattr(self.aggregator, 'set_num_owners'):
                self.aggregator.set_num_owners(plane, len(owners))
            if not logged:
                ps = owners[0].models[plane].param_summary()
                self.logger.info(
                    f'[params] per plane model: total={ps["total"]:,} trainable={ps["trainable"]:,} '
                    f'shared(communicated)={ps["shared"]:,} private_trainable={ps["private_trainable"]:,} '
                    f'feature_dim={ps["feature_dim"]}')
                logged = True

    def initialize_global_weights_from_clients(self) -> None:
        initial_global: Dict[str, Dict[str, torch.Tensor]] = {}
        for plane in PLANES:
            source = next((c for c in self.clients.values() if plane in c.models), None)
            if source is None:
                continue
            canonical = {k: v.detach().cpu().clone() for k, v in source.models[plane].state_dict().items()}
            initial_global[plane] = self.aggregator.shared_subset(plane, canonical)
            n = 0
            for client in self.clients.values():
                if plane in client.models:
                    client.load_global_weights(plane, canonical)
                    n += 1
            self.logger.info(f'Initialized global W0 for plane={plane} from {source.client_id}; synchronized {n} client(s).')
        if self.aggregator.shares_weights:
            self.aggregator.global_weights = initial_global
        if self.aggregator.name == 'scaffold':
            self.aggregator.global_control = {
                plane: {k: torch.zeros_like(v) for k, v in state.items()} for plane, state in initial_global.items()}
        self.logger.info(f'Round-0 global initialization complete for planes={list(initial_global.keys())}.')

    def distribute_to_client(self, client: FedClient, round_id: int) -> Dict[str, Any]:
        payload: Dict[str, Any] = {'weights': {}, 'prototypes': {}, 'scaffold_global_control': {}}
        for plane in client.available_planes:
            dist = self.aggregator.distribute(client_id=client.client_id, plane=plane)
            if self.aggregator.name == 'fedproto':
                payload['prototypes'][plane] = dist
            elif self.aggregator.name == 'scaffold':
                payload['weights'][plane] = dist['weights']
                payload['scaffold_global_control'][plane] = dist['global_control']
            else:
                payload['weights'][plane] = dist
        return payload

    def _log_downlink(self, round_id: int, client: FedClient, payload: Dict[str, Any]) -> None:
        for plane in client.available_planes:
            log = lambda kind, n: self.comm_tracker.log(round_id, client.client_id, plane, 'downlink', kind, n)
            log('weights', state_dict_bytes(payload['weights'].get(plane)))
            log('protos', state_dict_bytes(payload['prototypes'].get(plane)))
            log('control', state_dict_bytes(payload['scaffold_global_control'].get(plane)))

    def _log_uplink(self, round_id: int, update: Dict[str, Any]) -> None:
        log = lambda kind, n: self.comm_tracker.log(round_id, update['client_id'], update['plane'], 'uplink', kind, n)
        log('weights', state_dict_bytes(update.get('weights')))
        log('protos', state_dict_bytes(update.get('prototypes')) + BYTES_PER_COUNT * len(update.get('proto_counts') or {}))
        log('control', state_dict_bytes(update.get('control_delta')))

    def _scratch_model(self, plane: str) -> torch.nn.Module:
        if plane not in self._eval_models:
            donor = next(c.models[plane] for c in self.clients.values() if plane in c.models)
            self._eval_models[plane] = copy.deepcopy(donor).to(self.device).eval()
        return self._eval_models[plane]

    def _deployed_state(self, client: FedClient, plane: str) -> Dict[str, torch.Tensor]:
        state = {k: v.detach().cpu().clone() for k, v in client.models[plane].state_dict().items()}
        if self.aggregator.shares_weights:
            for k, v in (self.aggregator.global_weights.get(plane) or {}).items():
                if k not in state:
                    raise KeyError(f'global parameter {k!r} (plane {plane}) does not exist in {client.client_id} model')
                state[k] = v.detach().cpu().to(state[k].dtype).clone()
        return state

    @torch.no_grad()
    def evaluate_on_tune(self) -> Dict[str, Any]:
        from training import multitask_metrics_from_arrays, collect_logits_labels
        from training.losses import build_classification_loss

        loss_fn = build_classification_loss(self.cfg)
        clamp = float(self.cfg.get('training', {}).get('logit_clamp', 30.0))
        metrics: Dict[str, Any] = {'per_plane': {}, 'n_tune': {}}
        self._last_deployed = {cid: {} for cid in self.clients}

        for plane in PLANES:
            owners = [c for c in self.clients.values() if plane in c.models]
            if not owners:
                continue
            scratch = self._scratch_model(plane)
            logit_parts, label_parts = [], []
            for client in owners:
                state = self._deployed_state(client, plane)
                self._last_deployed[client.client_id][plane] = state
                if client.num_tune_samples(plane) == 0:
                    continue
                load_state_checked(scratch, state, context=f'{client.client_id}/{plane} deployed')
                lg, lb = collect_logits_labels(scratch, client.tune_loaders[plane], device=self.device)
                logit_parts.append(lg)
                label_parts.append(lb)
            if not logit_parts:
                continue
            logits, labels = np.concatenate(logit_parts, axis=0), np.concatenate(label_parts, axis=0)
            logits_c = np.clip(logits, -clamp, clamp) if clamp > 0 else logits
            probs = 1.0 / (1.0 + np.exp(-logits_c))
            full = multitask_metrics_from_arrays(probs, labels, self.tasks)
            m = dict(full['mean'])
            m['per_task'] = {t: full[t] for t in self.tasks}
            loss = float(loss_fn(torch.from_numpy(logits_c).float(), torch.from_numpy(labels).float(), pos_weight=None).item()) \
                if (labels != -1).any() else None
            m['loss'] = loss if (loss is not None and np.isfinite(loss)) else None
            metrics['per_plane'][plane] = m
            metrics['n_tune'][plane] = int(labels.shape[0])

        aucs = [v['auc'] for v in metrics['per_plane'].values() if v.get('auc') is not None]
        losses = [v['loss'] for v in metrics['per_plane'].values() if v.get('loss') is not None]
        metrics['mean_auc'] = float(sum(aucs) / len(aucs)) if aucs else 0.0
        metrics['mean_loss'] = float(sum(losses) / len(losses)) if losses else None
        per_task: Dict[str, List[float]] = {t: [] for t in self.tasks}
        for v in metrics['per_plane'].values():
            for t in self.tasks:
                a = (v['per_task'].get(t) or {}).get('auc')
                if a is not None:
                    per_task[t].append(a)
        metrics['per_task_mean_auc'] = {t: (float(sum(x) / len(x)) if x else 0.0) for t, x in per_task.items()}
        return metrics

    def _client_opt_state(self) -> dict:
        out: dict = {}
        for cid, c in self.clients.items():
            sc = {p: {k: v.detach().cpu() for k, v in c.get_scaffold_control(p).items()}
                  for p in c.available_planes if c.get_scaffold_control(p)}
            prev = {p: {k: v.detach().cpu() for k, v in c._prev_local_state[p].items()}
                    for p in c.available_planes if p in c._prev_local_state}
            if sc or prev:
                out[cid] = {'scaffold_control': sc, 'prev_local': prev}
        return out

    def _restore_client_opt_state(self, state: dict) -> None:
        for cid, st in (state or {}).items():
            c = self.clients.get(cid)
            if c is None:
                continue
            for p, ctrl in (st.get('scaffold_control') or {}).items():
                c.set_scaffold_control(p, ctrl)
            for p, prev in (st.get('prev_local') or {}).items():
                c._prev_local_state[p] = {k: v.detach().clone() for k, v in prev.items()}

    def _resume(self, path: str) -> int:
        self.logger.info(f'Resuming from checkpoint: {path}')
        outer = load_checkpoint(path, map_location=self.device)
        ckpt = outer.get('resume_state') or outer
        completed = int(ckpt.get('round', -1))
        for cid, plane_sd in _to_device(ckpt.get('client_states', {}), self.device).items():
            for plane, sd in plane_sd.items():
                if cid in self.clients and plane in self.clients[cid].models:
                    load_state_checked(self.clients[cid].models[plane], sd, context=f'resume {cid}/{plane}')
        server_state = _to_device(ckpt.get('server_state', {}) or {}, self.device)
        if server_state.get('global_weights') is not None and self.aggregator.shares_weights:
            self.aggregator.global_weights = server_state['global_weights']
        if server_state.get('global_protos') is not None and hasattr(self.aggregator, 'global_protos'):
            self.aggregator.global_protos = server_state['global_protos']
        if server_state.get('global_control') is not None and hasattr(self.aggregator, 'global_control'):
            self.aggregator.global_control = server_state['global_control']
        if server_state.get('global_control') is not None and hasattr(self.aggregator, 'global_control'):
            self.logger.info('  [resume] SCAFFOLD global control variate restored.')
        self._restore_client_opt_state(server_state.get('per_client_opt_state'))
        if server_state.get('per_client_opt_state'):
            self.logger.info(f'  [resume] per-client optimizer state restored for {len(server_state["per_client_opt_state"])} client(s).')
        rng = outer.get('rng_state')
        if rng:
            random.setstate(rng['python'])
            np.random.set_state(rng['numpy'])
            torch.set_rng_state(rng['torch_cpu'].cpu())
            if torch.cuda.is_available() and rng.get('torch_cuda') is not None:
                torch.cuda.set_rng_state_all([v.cpu() for v in rng['torch_cuda']])
        else:
            self.logger.warning('Resumed without RNG state: exact reproduction is not guaranteed.')
        metrics = ckpt.get('metrics', {}) or {}
        self._round_history = list(metrics.get('history_so_far', []))
        if outer.get('comm_cost'):
            self.comm_tracker.restore(outer['comm_cost'])
        elif self._round_history:
            raise RuntimeError('Cannot safely resume legacy checkpoint without decomposed communication history.')
        key = 'mean_loss' if self.save_best_metric == 'loss' else 'mean_auc'
        for rec in self._round_history:
            if rec.get(key) is not None:
                self.best_tracker.update(rec[key], rec.get('round', 0))
        self._resumed_no_improve = int(metrics.get('rounds_without_improvement', 0))
        self.logger.info(f'  Resumed at round {completed + 1} (completed through round {completed}). '
                         f'best_round={self.best_tracker.best_round} best_value={self.best_tracker.best_value} '
                         f'rounds_without_improvement={self._resumed_no_improve}')
        if completed + 1 >= self.num_rounds:
            self.logger.info(f'  Checkpoint is already at/past num_rounds={self.num_rounds} -- nothing to resume. '
                             f'Increase num_rounds or delete checkpoint_dir to start a fresh run.')
        return completed + 1

    def run(self, checkpoint_dir: Optional[str] = None, resume_from: Optional[str] = None,
            auto_resume: bool = True) -> List[Dict[str, Any]]:
        assert self.clients, 'call register_clients() before run()'
        patience = int(self.cfg['federated'].get('early_stop_patience', 0))
        no_improve, start_round = 0, 0

        resume_path = resume_from or (find_latest_checkpoint(checkpoint_dir) if (auto_resume and checkpoint_dir) else None)
        if resume_path:
            start_round = self._resume(resume_path)
            no_improve = self._resumed_no_improve
        else:
            self.initialize_global_weights_from_clients()

        for round_id in range(start_round, self.num_rounds):
            t0 = time.time()
            all_updates: List[Dict[str, Any]] = []
            for client in self.clients.values():
                payload = self.distribute_to_client(client, round_id)
                self._log_downlink(round_id, client, payload)
                uploads = client.local_train(round_id, payload, self.aggregator)
                for u in uploads:
                    self._log_uplink(round_id, u)
                all_updates.extend(uploads)
            self.aggregator.aggregate(all_updates, round_id=round_id)
            self.comm_tracker.close_round(round_id)

            ev = self.evaluate_on_tune()
            mean_auc, mean_loss, per_plane = ev['mean_auc'], ev['mean_loss'], ev['per_plane']
            selection_value = mean_loss if self.save_best_metric == 'loss' else mean_auc
            if selection_value is None:
                raise RuntimeError(f'Cannot select best checkpoint by {self.save_best_metric!r}: no usable tune value.')

            per_round = self.comm_tracker.per_round_total()
            round_bytes = per_round[-1] if per_round else 0
            round_mb = round_bytes / 1e6
            from training import format_auc
            std = float(np.std([v['auc'] for v in per_plane.values() if v.get('auc') is not None] or [0.0]))
            best_so_far = selection_value if self.best_tracker.is_better(selection_value) else self.best_tracker.best_value
            per_task = ev['per_task_mean_auc']
            task_str = ', '.join(f'{t.capitalize()}={per_task.get(t, 0.0):.4f}' for t in self.tasks)
            plane_str = ', '.join(f'{p[:3]}={format_auc(v.get("auc"))}' for p, v in per_plane.items())
            loss_str = f'{mean_loss:.4f}' if mean_loss is not None else 'N/A'
            self.logger.info(
                f'Round {round_id:>3d}/{self.num_rounds - 1} | TUNE AUC ({task_str}) | mean={mean_auc:.4f} '
                f'(±{std:.4f} over planes: {plane_str}) | tune loss={loss_str} | '
                f'best tune {self.save_best_metric}={best_so_far:.4f} | {time.time() - t0:.0f}s | comm {round_mb:.1f} MB')

            def _col(key):
                return [u[key] for u in all_updates if key in u]
            drifts, maxw = _col('weight_drift_l2'), _col('max_abs_weight')
            rms, maxwt = _col('weight_drift_rms_trainable'), _col('max_abs_weight_trainable')
            record = {
                'round': round_id, 'mean_auc': mean_auc, 'mean_loss': mean_loss, 'selection_split': 'tune',
                'n_tune': ev['n_tune'], 'selection_metric': self.save_best_metric, 'selection_value': float(selection_value),
                'per_plane': per_plane, 'per_task_mean_auc': per_task,
                'comm_bytes_cum': self.comm_tracker.total(), 'comm_bytes_round': round_bytes,
                'comm_mb_round': round(round_mb, 2),
                'comm_by_client_plane': self.comm_tracker.last_round_breakdown,
                'selected_clients': list(self.clients), 'num_clients_total': len(self.clients),
                'mean_weight_drift_l2': (sum(drifts) / len(drifts)) if drifts else None,
                'max_abs_weight': max(maxw) if maxw else None,
                'mean_weight_drift_rms_trainable': (sum(rms) / len(rms)) if rms else None,
                'max_abs_weight_trainable': max(maxwt) if maxwt else None,
            }
            self._round_history.append(record)

            is_new_best = self.best_tracker.update(selection_value, round_id)
            no_improve = 0 if is_new_best else no_improve + 1
            if checkpoint_dir:
                per_client_weights = {cid: dict(self._last_deployed.get(cid, {})) for cid in self.clients}
                server_state = {
                    'global_weights': self.aggregator.global_weights if self.aggregator.shares_weights else None,
                    'global_protos': getattr(self.aggregator, 'global_protos', None),
                    'global_control': getattr(self.aggregator, 'global_control', None),
                    'per_client_opt_state': self._client_opt_state(),
                }
                payload = {
                    'cfg': self.cfg, 'aggregation': self.aggregation_name, 'selection_split': 'tune',
                    'comm_cost': self.comm_tracker.summary(),
                    'rng_state': {
                        'python': random.getstate(), 'numpy': np.random.get_state(),
                        'torch_cpu': torch.get_rng_state(),
                        'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    },
                    'per_client_weights': per_client_weights, 'metrics': record,
                    'resume_state': {
                        'round': round_id, 'client_states': per_client_weights, 'server_state': server_state,
                        'metrics': {'history_so_far': list(self._round_history), 'rounds_without_improvement': no_improve},
                    },
                }
                from utils.checkpoint import save_checkpoint
                save_checkpoint(payload, checkpoint_dir, 'last.pt')
                if is_new_best:
                    save_best_checkpoint(checkpoint_dir=checkpoint_dir, round_id=round_id,
                                         metric_name=self.best_tracker.metric_name, metric_value=float(selection_value),
                                         payload=payload)
            if patience > 0 and no_improve >= patience:
                self.logger.info(f'Early stopping triggered: no improvement for {patience} consecutive rounds. '
                                 f'Best {self.save_best_metric}={self.best_tracker.best_value:.4f} at round {self.best_tracker.best_round}.')
                break
        return self._round_history

    def save_history(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        out = {
            'rounds': self._round_history,
            'comm_cost': self.comm_tracker.summary(),
            'best': {'round': self.best_tracker.best_round, 'metric_name': self.best_tracker.metric_name,
                     'metric_value': self.best_tracker.best_value},
        }
        with open(path, 'w') as f:
            json.dump(out, f, indent=2, default=float)
