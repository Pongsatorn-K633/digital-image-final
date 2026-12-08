"""Frozen pretrained backbone -> embedding matrix. Knows nothing about labels or heads."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import timm
import torch
from torch.utils.data import DataLoader

from .config import ModelConfig
from .dataset import CropDataset


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_backbone(name: str, device: torch.device) -> torch.nn.Module:
    model = timm.create_model(name, pretrained=True, num_classes=0)  # num_classes=0 -> pooled features
    return model.eval().to(device)


@torch.inference_mode()
def extract_features(paths: Sequence[Path], cfg: ModelConfig,
                     model: torch.nn.Module | None = None) -> np.ndarray:
    device = pick_device()
    model = model or load_backbone(cfg.backbone, device)
    loader = DataLoader(CropDataset(paths, cfg.image_size), batch_size=cfg.batch_size, num_workers=0)
    chunks = []
    for batch in loader:
        batch = batch.to(device)
        feats = model(batch)
        if cfg.use_tta_flip:
            feats = (feats + model(torch.flip(batch, dims=[3]))) / 2
        chunks.append(feats.float().cpu().numpy())
    return np.concatenate(chunks) if chunks else np.empty((0, model.num_features), np.float32)
