"""Dataset loading and image transforms.

Expected folder layout (created by the scripts in `scripts/`):

    data/<dataset_name>/
        train/real/*.jpg   train/fake/*.jpg
        val/real/*.jpg     val/fake/*.jpg
        test/real/*.jpg    test/fake/*.jpg

Folder names are matched case-insensitively, so REAL/FAKE also work.
"""

from __future__ import annotations

import io
import random
from pathlib import Path
from typing import Callable, Optional

from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from . import CLASS_TO_IDX

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------- #
# Discovering files
# --------------------------------------------------------------------------- #
def _find_child(parent: Path, name: str) -> Optional[Path]:
    if not parent.is_dir():
        return None
    for child in parent.iterdir():
        if child.is_dir() and child.name.lower() == name.lower():
            return child
    return None


def find_split_dir(data_dir: str | Path, split: str) -> Path:
    data_dir = Path(data_dir)
    aliases = {"val": ["val", "valid", "validation"], "train": ["train"], "test": ["test"]}
    for alias in aliases.get(split, [split]):
        found = _find_child(data_dir, alias)
        if found is not None:
            return found
    raise FileNotFoundError(
        f"Could not find a '{split}' folder inside {data_dir}. "
        "Expected data/<name>/{train,val,test}/{real,fake}/ - see docs/DATASETS.md"
    )


def list_images(split_dir: str | Path) -> list[tuple[Path, int]]:
    """Return [(path, label), ...] for all images in split_dir/{real,fake}."""
    split_dir = Path(split_dir)
    samples: list[tuple[Path, int]] = []
    for cls, label in CLASS_TO_IDX.items():
        cls_dir = _find_child(split_dir, cls)
        if cls_dir is None:
            continue
        for p in sorted(cls_dir.rglob("*")):
            if p.suffix.lower() in IMG_EXTS and p.is_file():
                samples.append((p, label))
    if not samples:
        raise FileNotFoundError(f"No images found in {split_dir}/real or {split_dir}/fake")
    return samples


# --------------------------------------------------------------------------- #
# Augmentations / perturbations
# --------------------------------------------------------------------------- #
def jpeg_compress(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


class RandomJPEG:
    """Re-save as JPEG at a random quality. Makes the model robust to social-media
    compression, which otherwise destroys many 'fake' fingerprints."""

    def __init__(self, p: float = 0.5, quality: tuple[int, int] = (60, 100)):
        self.p, self.quality = p, quality

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p:
            return jpeg_compress(img, random.randint(*self.quality))
        return img


class RandomBlur:
    def __init__(self, p: float = 0.2, radius: tuple[float, float] = (0.2, 1.2)):
        self.p, self.radius = p, radius

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p:
            return img.filter(ImageFilter.GaussianBlur(random.uniform(*self.radius)))
        return img


def build_transforms(img_size: int, train: bool) -> Callable:
    normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    if train:
        return transforms.Compose([
            RandomJPEG(p=0.5),
            RandomBlur(p=0.2),
            transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.1, 0.1, 0.1, 0.02),
            transforms.ToTensor(),
            normalize,
        ])
    return transforms.Compose([
        transforms.Resize(img_size),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        normalize,
    ])


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class DeepfakeImageDataset(Dataset):
    def __init__(
        self,
        samples: list[tuple[Path, int]],
        transform: Callable,
        pre_transform: Optional[Callable] = None,
    ):
        self.samples = samples
        self.transform = transform
        self.pre_transform = pre_transform  # e.g. face crop or a robustness perturbation

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        with Image.open(path) as im:
            img = im.convert("RGB")
        if self.pre_transform is not None:
            img = self.pre_transform(img)
        return self.transform(img), float(label)

    @property
    def labels(self) -> list[int]:
        return [lbl for _, lbl in self.samples]


def _limit(samples: list, limit: Optional[int], seed: int) -> list:
    """Balanced random subset (half real, half fake) for quick experiments."""
    if not limit or limit >= len(samples):
        return samples
    rng = random.Random(seed)
    real = [s for s in samples if s[1] == 0]
    fake = [s for s in samples if s[1] == 1]
    rng.shuffle(real)
    rng.shuffle(fake)
    half = limit // 2
    picked = real[:half] + fake[: limit - half]
    rng.shuffle(picked)
    return picked


def make_dataset(
    data_dir: str | Path,
    split: str,
    img_size: int,
    train: bool = False,
    limit: Optional[int] = None,
    seed: int = 42,
    pre_transform: Optional[Callable] = None,
) -> DeepfakeImageDataset:
    samples = _limit(list_images(find_split_dir(data_dir, split)), limit, seed)
    return DeepfakeImageDataset(samples, build_transforms(img_size, train), pre_transform)


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool, num_workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=num_workers > 0,
    )


def class_counts(dataset: DeepfakeImageDataset) -> dict[str, int]:
    labels = dataset.labels
    return {"real": labels.count(0), "fake": labels.count(1)}
