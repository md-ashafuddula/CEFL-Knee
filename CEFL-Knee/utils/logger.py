import logging
import os
import sys
from typing import Dict, Optional

_LOGGERS: Dict[str, logging.Logger] = {}
_FORMAT = logging.Formatter(
    fmt='[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)

_RUN_FILE_HANDLER: Optional[logging.Handler] = None
_RUN_FILE_PATH: Optional[str] = None

def set_run_log_file(path: str) -> str:
    global _RUN_FILE_HANDLER, _RUN_FILE_PATH
    path = os.path.abspath(path)
    if _RUN_FILE_PATH == path:
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new_handler = logging.FileHandler(path, mode='a')
    new_handler.setFormatter(_FORMAT)
    for lg in _LOGGERS.values():
        if _RUN_FILE_HANDLER is not None:
            lg.removeHandler(_RUN_FILE_HANDLER)
        lg.addHandler(new_handler)
    if _RUN_FILE_HANDLER is not None:
        _RUN_FILE_HANDLER.close()
    _RUN_FILE_HANDLER, _RUN_FILE_PATH = new_handler, path
    return path

def get_logger(
    name: str = 'FedELMRNet',
    log_dir: Optional[str] = None,
    level: int = logging.INFO,
    verbose: bool = True,
) -> logging.Logger:
    if log_dir is not None:
        set_run_log_file(os.path.join(log_dir, 'run.log'))
    if name in _LOGGERS:
        return _LOGGERS[name]

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    logger.handlers.clear()
    if verbose:
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(level)
        ch.setFormatter(_FORMAT)
        logger.addHandler(ch)
    elif _RUN_FILE_HANDLER is None:

        err = logging.StreamHandler(sys.stderr)
        err.setLevel(logging.WARNING)
        err.setFormatter(_FORMAT)
        logger.addHandler(err)
    if _RUN_FILE_HANDLER is not None:
        logger.addHandler(_RUN_FILE_HANDLER)
    _LOGGERS[name] = logger
    return logger

def log_client_summary(
    logger: logging.Logger,
    client_plane_config: Dict[str, list],
    client_counts: Dict[str, Dict[str, Dict[str, int]]],
    client_aug: Optional[Dict[str, list]] = None,
) -> None:
    logger.info('Client dataset summary:')
    for cid, planes in client_plane_config.items():
        for p in planes:
            counts = client_counts.get(cid, {}).get(p, {'train': 0, 'tune': 0})
            logger.info(
                f'  {cid}/{p}: {counts.get("train", 0)} train, '
                f'{counts.get("tune", 0)} tune'
            )
    if client_aug is not None:
        logger.info('Client augmentation summary:')
        for cid, augs in client_aug.items():
            logger.info(f'  {cid}: augmentations={augs}')
