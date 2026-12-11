import os
import random
import numpy as np
import torch

def set_global_seed(seed: int, deterministic: bool = True) -> None:
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True

def stable_hash(text: str, mod: int = 997) -> int:
    import zlib
    return zlib.crc32(str(text).encode('utf-8')) % int(mod)

def get_client_rng(base_seed: int, offset: int, client_id: int) -> np.random.Generator:
    ss = np.random.SeedSequence([int(base_seed), int(offset), int(client_id)])
    return np.random.default_rng(ss)
