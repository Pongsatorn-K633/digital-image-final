"""Paths and hyper-parameters. Pure data, no logic, no heavy imports."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT.parent  # final_state_classification/


@dataclass(frozen=True)
class DataConfig:
    image_root: Path = DATASET_ROOT / "crop_image"
    csv_root: Path = DATASET_ROOT / "csv_raw"
    csv_glob: str = "pipeline_summary_*.winclip.csv"
    csv_prefix: str = "pipeline_summary_"
    csv_suffix: str = ".winclip.csv"
    score_columns: tuple[str, ...] = ("anomaly_score", "text_score", "visual_ref_score")


@dataclass(frozen=True)
class ModelConfig:
    backbone: str = "convnext_tiny"  # any timm name, e.g. resnet50, efficientnet_b0
    image_size: int = 224
    batch_size: int = 32
    use_tta_flip: bool = True  # average features of image and its horizontal flip
    use_winclip_scores: bool = False  # append WinCLIP scores to the embedding
    C: float = 1.0  # inverse L2 strength of logistic regression


@dataclass(frozen=True)
class TrainConfig:
    n_folds: int = 5
    seed: int = 42
    out_dir: Path = PROJECT_ROOT / "outputs"
    cache_dir: Path = PROJECT_ROOT / "outputs" / "feature_cache"
    aug_dir: Path = PROJECT_ROOT / "outputs" / "augmented_normals"
    balance: bool = False  # augment normals (rotate/flip) in the training folds
    aug_per_image: int = 3  # rotate/flip copies per normal crop (1..7)
    oversample: bool = True  # random-oversample normals if still fewer than defects after augmenting


@dataclass(frozen=True)
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
