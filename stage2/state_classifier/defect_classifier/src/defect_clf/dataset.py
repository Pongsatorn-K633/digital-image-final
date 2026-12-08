"""Image loading and preprocessing: aspect-preserving letterbox to a square."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def letterbox(img: Image.Image, size: int) -> Image.Image:
    """Resize keeping aspect ratio, pad to size x size with the ImageNet mean colour."""
    img = ImageOps.contain(img.convert("RGB"), (size, size), Image.BICUBIC)
    canvas = Image.new("RGB", (size, size), tuple(int(m * 255) for m in IMAGENET_MEAN))
    canvas.paste(img, ((size - img.width) // 2, (size - img.height) // 2))
    return canvas


def to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - np.array(IMAGENET_MEAN, np.float32)) / np.array(IMAGENET_STD, np.float32)
    return torch.from_numpy(arr).permute(2, 0, 1)


class CropDataset(Dataset):
    def __init__(self, paths: Sequence[Path], image_size: int):
        self.paths, self.size = list(paths), image_size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> torch.Tensor:
        with Image.open(self.paths[i]) as im:
            return to_tensor(letterbox(im, self.size))
