"""Utility helpers for reproducible local training and testing."""

from __future__ import annotations

import logging
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
import torch
import yaml


def seed_everything(seed: int) -> None:
    """Fix common random seeds for reproducible local runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(config_path: str | Path, project_root: str | Path) -> Dict[str, Any]:
    """Load YAML config and resolve all configured paths under project root."""
    project_root = Path(project_root).resolve()
    config_path = Path(config_path)
    if not config_path.is_absolute():
        config_path = project_root / config_path
    with config_path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    cfg["project_root"] = str(project_root)
    cfg["config_path"] = str(config_path.resolve())
    for key, value in cfg.get("paths", {}).items():
        if isinstance(value, str):
            path_value = Path(value)
            cfg["paths"][key] = str(path_value if path_value.is_absolute() else (project_root / path_value).resolve())
    return cfg


def ensure_directories(paths: Iterable[str | Path]) -> None:
    """Create output directories if they do not already exist."""
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


def resolve_device(device_name: str) -> torch.device:
    """Resolve 'auto', 'cuda' or 'cpu' to a torch device."""
    device_name = (device_name or "auto").lower()
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Config requested CUDA, but torch.cuda.is_available() is False.")
    return torch.device(device_name)


def setup_console_logger(name: str) -> logging.Logger:
    """Create a console-only logger."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger


def checkpoint_state_dict(raw_checkpoint: Any) -> Dict[str, torch.Tensor]:
    """Extract a state dict from common checkpoint formats."""
    if isinstance(raw_checkpoint, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in raw_checkpoint and isinstance(raw_checkpoint[key], dict):
                return raw_checkpoint[key]
    return raw_checkpoint


def remap_legacy_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Map old training keys to the cleaned AOP-DMMG module names."""
    remapped = {}
    for key, value in state_dict.items():
        new_key = key
        if new_key.startswith("module."):
            new_key = new_key[len("module.") :]
        if new_key.startswith("peptide_model."):
            new_key = new_key.replace("peptide_model.", "sequence_branch.", 1)
        if "bi_rnn" in new_key:
            new_key = new_key.replace("bi_rnn", "bi_gru")
        if new_key.startswith("fc."):
            new_key = new_key.replace("fc.", "classifier.", 1)
        remapped[new_key] = value
    return remapped


def load_model_weights(model: torch.nn.Module, checkpoint_path: str | Path, device: torch.device) -> None:
    """Load current or legacy model weights into a model instance."""
    try:
        raw = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:
        raw = torch.load(checkpoint_path, map_location=device)
    state_dict = remap_legacy_state_dict(checkpoint_state_dict(raw))
    model.load_state_dict(state_dict, strict=True)


def find_fold_checkpoints(checkpoint_dir: str | Path, num_folds: int) -> List[Path]:
    """Find a complete set of fold checkpoints in one directory."""
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_paths = [checkpoint_dir / f"best_model_fold{i}.pth" for i in range(1, num_folds + 1)]
    if all(path.is_file() for path in checkpoint_paths):
        return checkpoint_paths

    missing = [str(path) for path in checkpoint_paths if not path.is_file()]
    raise FileNotFoundError("Could not find a complete set of fold checkpoints. Missing: " + "; ".join(missing))
