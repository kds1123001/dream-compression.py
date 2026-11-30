import os
import sys
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

try:
    import data as repo_data
except Exception:
    repo_data = None


def build_pendulum_dataset(num_samples=96, seq_len=5, size=64):
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    all_seqs = []
    all_centers = []
    for i in range(num_samples):
        t0 = i * 0.45
        frames = []
        last_center = (size / 2.0, size / 2.0)
        for k in range(seq_len):
            tk = t0 + k * 0.35
            theta = 0.85 * np.sin(0.28 * tk)
            cx = (size / 2.0) + 18.0 * np.sin(theta)
            cy = 14.0 + 24.0 * np.cos(theta)
            last_center = (cx, cy)
            bg = np.full((size, size, 3), 0.12, dtype=np.float32)
            bg[:, :, 2] = 0.18 + 0.04 * np.sin(0.2 * xx)
            dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            bob = np.exp(-((dist / 4.2) ** 2))
            bg[:, :, 0] = np.clip(bg[:, :, 0] + 0.85 * bob, 0.0, 1.0)
            bg[:, :, 1] = np.clip(bg[:, :, 1] + 0.45 * bob, 0.0, 1.0)
            frames.append(bg)
        all_seqs.append(np.stack(frames, axis=0))
        all_centers.append(last_center)
    seq_tensor = torch.from_numpy(np.stack(all_seqs, axis=0)).permute(0, 1, 4, 2, 3)
    center_tensor = torch.tensor(all_centers, dtype=torch.float32)
    return TensorDataset(seq_tensor, center_tensor)


def make_single_user_sequence(cx, cy, vx, vy, seq_len=5, size=64):
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    frames = []
    for k in range(seq_len):
        offset = k - (seq_len - 1)
        px = np.clip(cx + offset * vx, 4.0, size - 5.0)
        py = np.clip(cy + offset * vy, 4.0, size - 5.0)
        bg = np.full((size, size, 3), 0.12, dtype=np.float32)
        bg[:, :, 2] = 0.18 + 0.04 * np.sin(0.2 * xx)
        dist = np.sqrt((xx - px) ** 2 + (yy - py) ** 2)
        bob = np.exp(-((dist / 4.2) ** 2))
        bg[:, :, 0] = np.clip(bg[:, :, 0] + 0.85 * bob, 0.0, 1.0)
        bg[:, :, 1] = np.clip(bg[:, :, 1] + 0.45 * bob, 0.0, 1.0)
        frames.append(bg)
    arr = np.stack(frames, axis=0)
    return torch.from_numpy(arr).permute(0, 3, 1, 2).unsqueeze(0)


def load_custom_npy_dataset(npy_path, size=64):
    if not os.path.isfile(npy_path):
        raise FileNotFoundError(f'Dataset file not found: {npy_path}')
    arr = np.load(npy_path).astype(np.float32)
    if arr.max() > 1.0:
        arr = arr / 255.0
    if arr.ndim != 5:
        raise ValueError(f'Expected 5D array, got {arr.shape}')
    seq_tensor = torch.from_numpy(arr).permute(0, 1, 4, 2, 3) if arr.shape[-1] in (1, 3) else torch.from_numpy(arr)
    centers = torch.full((seq_tensor.shape[0], 2), size / 2.0, dtype=torch.float32)
    return TensorDataset(seq_tensor, centers)


def get_dataloader(cfg):
    if cfg.dataset_mode == 'npy':
        dataset = load_custom_npy_dataset(cfg.custom_data_path, size=cfg.image_size)
    elif cfg.dataset_mode == 'repo' and repo_data is not None and hasattr(repo_data, 'get_dataloader'):
        loader = repo_data.get_dataloader()
        return loader, len(loader.dataset)
    else:
        dataset = build_pendulum_dataset(cfg.num_samples, cfg.seq_len, cfg.image_size)
    return DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True), len(dataset)
