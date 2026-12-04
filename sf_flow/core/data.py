from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


class ImageFolderDataset(Dataset):
    """Loads a flat or nested folder of images and normalizes them to [-1, 1]."""

    def __init__(self, image_dir, image_size=256, channels=1, recursive=False):
        self.image_dir = Path(image_dir)
        self.image_size = int(image_size)
        self.channels = int(channels)

        if not self.image_dir.exists():
            raise FileNotFoundError(f"Image directory does not exist: {self.image_dir}")

        iterator = self.image_dir.rglob("*") if recursive else self.image_dir.glob("*")
        self.image_files = sorted(
            p for p in iterator if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not self.image_files:
            raise ValueError(f"No image files found in {self.image_dir}")

        if self.channels == 1:
            pil_mode = "L"
            normalize_mean = [0.5]
            normalize_std = [0.5]
        elif self.channels == 3:
            pil_mode = "RGB"
            normalize_mean = [0.5, 0.5, 0.5]
            normalize_std = [0.5, 0.5, 0.5]
        else:
            raise ValueError("--channels must be 1 or 3")

        self.pil_mode = pil_mode
        self.transform = transforms.Compose(
            [
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(normalize_mean, normalize_std),
            ]
        )

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, index):
        path = self.image_files[index]
        with Image.open(path) as image:
            if self.channels == 1 and image.mode.startswith("I;16"):
                # PIL's convert("L") clips uint16 XCT pixels above 255 to white.
                pixels = np.asarray(image, dtype=np.float32) / 65535.0
                tensor = torch.from_numpy(pixels).unsqueeze(0)
                if tensor.shape[-2:] != (self.image_size, self.image_size):
                    tensor = F.interpolate(
                        tensor.unsqueeze(0),
                        size=(self.image_size, self.image_size),
                        mode="bilinear",
                        align_corners=False,
                    ).squeeze(0)
                tensor = tensor.mul(2.0).sub(1.0)
            else:
                tensor = self.transform(image.convert(self.pil_mode))
        return tensor, path.name


def create_dataloader(
    image_dir,
    image_size=256,
    channels=1,
    batch_size=16,
    num_workers=4,
    shuffle=True,
    recursive=False,
):
    dataset = ImageFolderDataset(
        image_dir=image_dir,
        image_size=image_size,
        channels=channels,
        recursive=recursive,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=shuffle,
        persistent_workers=num_workers > 0,
    )
    return dataset, loader
