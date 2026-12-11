from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

def load_state_checked(
    model: nn.Module,
    state: Dict[str, torch.Tensor],
    *,
    allow_partial: bool = False,
    context: str = '',
) -> None:
    result = model.load_state_dict(state, strict=False)
    missing, unexpected = list(result.missing_keys), list(result.unexpected_keys)
    where = f' [{context}]' if context else ''
    if unexpected:
        raise RuntimeError(f'load_state{where}: unexpected keys {unexpected[:6]}'
                           f'{" ..." if len(unexpected) > 6 else ""}')
    if missing and not allow_partial:
        raise RuntimeError(f'load_state{where}: missing keys {missing[:6]}'
                           f'{" ..." if len(missing) > 6 else ""}')
