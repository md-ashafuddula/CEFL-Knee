from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data import MRNetPlaneDataset, mrnet_collate, PLANES, PLANE_TO_INDEX
from models import build_backbone
from training.local_trainer import run_local_epochs
from training.losses import proto_key
from utils import get_logger, load_state_checked

class FedClient:
    def __init__(self, client_id: str, available_planes: List[str], partition_dir: str, cfg: dict, device: str = 'cpu') -> None:
        self.client_id = str(client_id)
        self.available_planes = list(available_planes)
        self.partition_dir = partition_dir
        self.cfg = cfg
        self.device = device
        self.logger = get_logger('FedClient', verbose=True)

        self.plane_mask = torch.zeros(len(PLANES), dtype=torch.float32)
        for p in self.available_planes:
            self.plane_mask[PLANE_TO_INDEX[p]] = 1.0

        self.models: Dict[str, nn.Module] = {}
        self.train_loaders: Dict[str, DataLoader] = {}
        self.tune_loaders: Dict[str, DataLoader] = {}
        self._prev_local_state: Dict[str, Dict[str, torch.Tensor]] = {}
        self._scaffold_control: Dict[str, Dict[str, torch.Tensor]] = {}

    def build(self) -> None:
        data_cfg = self.cfg.get('data', {})
        exp_cfg = self.cfg['experiment']
        tasks = list(exp_cfg['tasks'])
        paths = self.cfg['paths']
        model_cfg = dict(self.cfg.get('model', {}))
        model_cfg['num_tasks'] = len(tasks)

        lookup: Optional[Dict[str, List[int]]] = None
        from data.partition import detect_client_data_sources, build_per_client_multilabel_lookups
        source = detect_client_data_sources(self.partition_dir, [self.client_id])
        client_source = source.get(self.client_id, 'mrnet')
        if client_source == 'rijeka':
            lookup = build_per_client_multilabel_lookups(source, tasks, paths['mrnet_root'], paths.get('rijeka_root')).get(self.client_id)

        def dataset(split: str) -> MRNetPlaneDataset:
            return MRNetPlaneDataset(
                partition_dir=self.partition_dir, client_id=self.client_id, plane=plane, split=split,
                source_override=client_source,
                client_available_planes=self.available_planes,
                target_slices=int(data_cfg.get('mrnet_target_slices', 32)), image_size=int(data_cfg.get('image_size', 256)),
                multi_label=True, mrnet_root=paths['mrnet_root'], tasks=tasks, multitask_label_lookup=lookup,
            )

        for plane in self.available_planes:
            self.models[plane] = build_backbone(model_cfg).to(self.device)
            kw = dict(batch_size=int(data_cfg.get('batch_size', 1)), num_workers=int(data_cfg.get('num_workers', 0)),
                      collate_fn=mrnet_collate, drop_last=False)
            self.train_loaders[plane] = DataLoader(dataset('train'), shuffle=True, **kw)
            self.tune_loaders[plane] = DataLoader(dataset('tune'), shuffle=False, **kw)

    def num_train_samples(self, plane: str) -> int:
        loader = self.train_loaders.get(plane)
        return 0 if loader is None else len(loader.dataset)

    def num_tune_samples(self, plane: str) -> int:
        loader = self.tune_loaders.get(plane)
        return 0 if loader is None else len(loader.dataset)

    def load_global_weights(self, plane: str, state_dict: Dict[str, torch.Tensor]) -> None:
        if state_dict and plane in self.models:
            load_state_checked(self.models[plane], state_dict, allow_partial=True,
                               context=f'{self.client_id}/{plane} global weights')

    def snapshot_current_model(self, plane: str) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.models[plane].state_dict().items()}

    def get_scaffold_control(self, plane: str) -> Optional[Dict[str, torch.Tensor]]:
        return self._scaffold_control.get(plane)

    def set_scaffold_control(self, plane: str, control: Dict[str, torch.Tensor]) -> None:
        self._scaffold_control[plane] = {k: v.detach().clone() for k, v in control.items()}

    @torch.no_grad()
    def extract_prototypes(self, plane: str) -> Tuple[Dict[int, torch.Tensor], Dict[int, int]]:
        model = self.models[plane].eval()
        sums: Dict[int, torch.Tensor] = {}
        counts: Dict[int, int] = {}
        for imgs, labels, _mask, _meta in self.train_loaders[plane]:
            feats = model.forward_features(imgs.to(self.device)).detach().float().cpu()
            labels = labels.view(feats.size(0), -1)
            for t in range(labels.size(1)):
                for lab in (0, 1):
                    sel = labels[:, t] == lab
                    if bool(sel.any()):
                        key = proto_key(t, lab)
                        sums[key] = sums.get(key, 0) + feats[sel].sum(dim=0)
                        counts[key] = counts.get(key, 0) + int(sel.sum())
        return {k: sums[k] / counts[k] for k in sums}, counts

    def local_train(self, round_id: int, server_payload: Dict[str, Any], aggregator: Any) -> List[Dict[str, Any]]:
        strategy = aggregator.name
        extras = aggregator.local_extra()

        for plane, state in (server_payload.get('weights') or {}).items():
            self.load_global_weights(plane, state)
        controls = server_payload.get('scaffold_global_control') or {}
        protos = server_payload.get('prototypes') or {}

        updates: List[Dict[str, Any]] = []
        for plane in self.available_planes:
            if self.num_train_samples(plane) == 0:
                continue
            model = self.models[plane]
            w0 = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if v.is_floating_point()}

            info = run_local_epochs(
                model=model, loader=self.train_loaders[plane], plane=plane, client_id=self.client_id, cfg=self.cfg,
                round_id=round_id, aggregator_name=strategy, extras=extras, device=self.device,
                global_protos=protos.get(plane), prev_local_state=self._prev_local_state.get(plane),
                scaffold_global_control=controls.get(plane), scaffold_client_control=self.get_scaffold_control(plane),
                global_weight_ref=w0,
            )
            healthy = bool(info['training_healthy'])
            if not healthy:
                self.logger.warning(f'[non-finite] {self.client_id}/{plane} round {round_id}: reverting to pre-training weights')
                model.load_state_dict(w0, strict=False)

            update: Dict[str, Any] = {
                'client_id': self.client_id, 'plane': plane, 'num_samples': self.num_train_samples(plane),
                'plane_mask': self.plane_mask.clone(), 'num_local_steps': int(info['num_local_steps']),
                'mean_ce': float(info['mean_ce']), 'weights': None,
                'weight_drift_l2': float(info['weight_drift_l2']), 'max_abs_weight': float(info['max_abs_weight']),
                'weight_drift_rms_trainable': float(info['weight_drift_rms_trainable']),
                'max_abs_weight_trainable': float(info['max_abs_weight_trainable']),
            }
            if strategy == 'fedproto':
                update['prototypes'], update['proto_counts'] = self.extract_prototypes(plane)
            else:
                shared = model.shared_keys()
                update['weights'] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in shared}
                if strategy == 'scaffold' and healthy:
                    self.set_scaffold_control(plane, info['new_client_control'])
                    update['control_delta'] = {k: v for k, v in info['delta_client_control'].items() if k in shared}
            if not healthy or info['num_local_steps'] <= 0:
                self.logger.warning(f'[skip] {self.client_id}/{plane} round {round_id}: invalid or zero-step local update')
                continue
            updates.append(update)
            if strategy == 'moon':
                self._prev_local_state[plane] = self.snapshot_current_model(plane)
        return updates
