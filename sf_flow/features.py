"""ImageNet Inception features with the repository's grayscale preprocessing."""
from pathlib import Path

import numpy as np
from PIL import Image
import torch



def image_files(folder):
    files = sorted(p for p in Path(folder).iterdir()
                   if p.is_file() and p.suffix.lower() in {'.png', '.tif', '.tiff', '.jpg', '.jpeg', '.bmp'})
    if not files:
        raise ValueError(f'No images in {folder}')
    return files


def read_u8(path, size):
    with Image.open(path) as im:
        a = np.asarray(im)
    if a.ndim == 3:
        if a.shape[-1] != 3 or not np.all(a == a[..., :1]):
            raise ValueError(f'Expected grayscale or equal RGB channels: {path}')
        a = a[..., 0]
    if a.shape != (size, size) or a.dtype not in (np.uint8, np.uint16):
        raise ValueError(f'Expected native {size}x{size} uint8/uint16 image: {path}')
    return np.rint(a.astype(np.float64) / 257).astype(np.uint8) if a.dtype == np.uint16 else a


def extractor(device):
    from evaluation.fid_evaluate import InceptionFeatureExtractor
    return InceptionFeatureExtractor().to(device).eval().requires_grad_(False)


@torch.no_grad()
def extract(files, model, device, size, batch_size=16):
    chunks = []
    for start in range(0, len(files), batch_size):
        values = np.stack([read_u8(p, size) for p in files[start:start+batch_size]])
        images = torch.from_numpy(values).float().unsqueeze(1).to(device) / 255
        chunks.append(model(images).cpu())
    return torch.cat(chunks)


def fid_parts(features, reference):
    """Float64 FID using the same sample-space covariance identity as the paper."""
    x, r = np.asarray(features, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    if x.ndim != 2 or r.ndim != 2 or x.shape[1] != r.shape[1] or min(len(x), len(r)) < 2:
        raise ValueError('FID requires >=2 samples in each compatible feature matrix')
    mu, mean = r.mean(0), x.mean(0)
    a, b = (x-mean)/np.sqrt(len(x)-1), (r-mu)/np.sqrt(len(r)-1)
    covariance = b.T @ b
    gram = a @ covariance @ a.T
    eig = np.linalg.eigvalsh((gram+gram.T)/2)
    if eig.min() < -1e-5:
        raise ValueError('Invalid feature covariance')
    mean_term = float(np.square(mean-mu).sum())
    covariance_term = float(np.square(a).sum()+np.trace(covariance)-2*np.sqrt(eig.clip(0)).sum())
    return dict(fid=max(0., mean_term+covariance_term), fid_mean_term=mean_term,
                fid_covariance_term=covariance_term)
