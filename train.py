import argparse
import os
import glob
import random
from typing import List, Tuple, Dict, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from model import TransformerSR3D, ForwardOperatorFastFromLong

from PIL import Image
import matplotlib.pyplot as plt

try:
    import tifffile as tiff
    TIFF_OK = True
except Exception:
    TIFF_OK = False

def set_seed(seed: int = 1234):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def natural_sort_key(s: str):
    import re
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]

def list_slices(folder: str, ext: str) -> List[str]:
    paths = glob.glob(os.path.join(folder, f"*{ext}"))
    paths.sort(key=natural_sort_key)
    if not paths:
        raise FileNotFoundError(f"No files with extension '{ext}' found in: {folder}")
    return paths

def read_slice(path: str) -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()
    if ext in [".tif", ".tiff"]:
        if not TIFF_OK:
            raise ImportError("tifffile not installed. Run: pip install tifffile")
        img = tiff.imread(path)
    else:
        img = np.array(Image.open(path))
    if img.ndim == 3:
        img = img[..., 0]
    return img.astype(np.float32)

def load_volume_from_folder(folder: str, ext: str) -> np.ndarray:
    paths = list_slices(folder, ext)
    slices = [read_slice(p) for p in paths]
    vol = np.stack(slices, axis=0)
    return vol


def tensor_to_numpy(vol_t: torch.Tensor) -> np.ndarray:
    x = vol_t.detach().float().cpu().numpy()
    x = np.squeeze(x)
    return x.astype(np.float32)


def center_crop_hw(vol: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    D, H, W = vol.shape
    if target_h > H or target_w > W:
        raise ValueError(f"Cannot center crop {(H, W)} to {(target_h, target_w)}")
    y0 = (H - target_h) // 2
    x0 = (W - target_w) // 2
    return vol[:, y0:y0 + target_h, x0:x0 + target_w]


def compute_psnr(sr: np.ndarray, gt: np.ndarray) -> float:
    mse = float(np.mean((sr - gt) ** 2))
    if mse < 1e-12:
        return 100.0
    data_range = float(gt.max() - gt.min())
    if data_range < 1e-6:
        data_range = 1.0
    return 20.0 * np.log10(data_range) - 10.0 * np.log10(mse)


def _make_gaussian_window(win_size: int, sigma: float, device, dtype) -> torch.Tensor:
    coords = torch.arange(win_size, device=device, dtype=dtype) - win_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    g = (g / g.sum()).view(1, 1, -1, 1)
    w = g @ g.transpose(2, 3)
    return w


@torch.no_grad()
def _ssim2d_local_torch(x: torch.Tensor, y: torch.Tensor, data_range: float, win_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    w = _make_gaussian_window(win_size, sigma, x.device, x.dtype)

    mu_x = F.conv2d(x, w, padding=win_size // 2)
    mu_y = F.conv2d(y, w, padding=win_size // 2)

    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sig_x2 = F.conv2d(x * x, w, padding=win_size // 2) - mu_x2
    sig_y2 = F.conv2d(y * y, w, padding=win_size // 2) - mu_y2
    sig_xy = F.conv2d(x * y, w, padding=win_size // 2) - mu_xy

    K1, K2 = 0.01, 0.03
    C1 = (K1 * data_range) ** 2
    C2 = (K2 * data_range) ** 2

    ssim_map = ((2.0 * mu_xy + C1) * (2.0 * sig_xy + C2)) / ((mu_x2 + mu_y2 + C1) * (sig_x2 + sig_y2 + C2) + 1e-12)
    return ssim_map.mean(dim=(1, 2, 3))


def compute_psnr_ssim_3d(sr: np.ndarray, gt: np.ndarray) -> Tuple[float, float]:
    assert sr.shape == gt.shape, (sr.shape, gt.shape)

    psnr = compute_psnr(sr, gt)

    data_range = float(gt.max() - gt.min())
    if data_range < 1e-6:
        data_range = 1.0

    x = torch.from_numpy(sr[:, None, ...])
    y = torch.from_numpy(gt[:, None, ...])
    ssim_vals = _ssim2d_local_torch(x, y, data_range=data_range)
    return float(psnr), float(ssim_vals.mean().item())


def ssim2d_local_torch_diff(x: torch.Tensor, y: torch.Tensor, data_range: torch.Tensor, win_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    w = _make_gaussian_window(win_size, sigma, x.device, x.dtype)

    mu_x = F.conv2d(x, w, padding=win_size // 2)
    mu_y = F.conv2d(y, w, padding=win_size // 2)

    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sig_x2 = F.conv2d(x * x, w, padding=win_size // 2) - mu_x2
    sig_y2 = F.conv2d(y * y, w, padding=win_size // 2) - mu_y2
    sig_xy = F.conv2d(x * y, w, padding=win_size // 2) - mu_xy

    K1, K2 = 0.01, 0.03
    C1 = (K1 * data_range) ** 2
    C2 = (K2 * data_range) ** 2

    ssim_map = ((2.0 * mu_xy + C1) * (2.0 * sig_xy + C2)) / ((mu_x2 + mu_y2 + C1) * (sig_x2 + sig_y2 + C2) + 1e-12)
    return ssim_map.mean(dim=(1, 2, 3))


class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        for name, p in model.named_parameters():
            if p.requires_grad:
                self.shadow[name] = p.detach().clone()

    @torch.no_grad()
    def update(self, model: nn.Module):
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            self.shadow[name].mul_(self.decay).add_(p.detach(), alpha=(1.0 - self.decay))

    def apply_shadow(self, model: nn.Module):
        self.backup = {}
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            self.backup[name] = p.detach().clone()
            p.data.copy_(self.shadow[name].data)

    def restore(self, model: nn.Module):
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            p.data.copy_(self.backup[name].data)
        self.backup = {}


def save_triplet_row_png(lr: np.ndarray, sr: np.ndarray, gt: np.ndarray, out_path: str, title: str = ""):
    D = gt.shape[0]
    z = D // 2

    lr_view = lr[z]
    sr_slice = sr[z]
    gt_slice = gt[z]

    vmin = float(gt_slice.min())
    vmax = float(gt_slice.max())
    if abs(vmax - vmin) < 1e-6:
        vmax = vmin + 1.0

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(lr_view, cmap="gray", vmin=vmin, vmax=vmax)
    axes[0].set_title("Input")
    axes[1].imshow(sr_slice, cmap="gray", vmin=vmin, vmax=vmax)
    axes[1].set_title("Predicted")
    axes[2].imshow(gt_slice, cmap="gray", vmin=vmin, vmax=vmax)
    axes[2].set_title("GT")

    for ax in axes:
        ax.axis("off")

    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_metrics_csv(csv_path: str, out_dir: str):
    if not os.path.exists(csv_path):
        print(f"[WARN] metrics csv not found: {csv_path}")
        return

    data = np.genfromtxt(
        csv_path,
        delimiter=",",
        names=True,
        dtype=None,
        encoding="utf-8"
    )

    data = np.atleast_1d(data)
    epochs = data["epoch"]
    psnr = data["psnr"]
    ssim = data["ssim"]

    if {"train_loss", "val_loss"}.issubset(data.dtype.names or ()):
        train_loss = data["train_loss"]
        val_loss = data["val_loss"]
        plt.figure(figsize=(7, 5))
        plt.plot(
            epochs,
            train_loss,
            linewidth=2,
            label="Training reconstruction loss"
        )

        plt.plot(
            epochs,
            val_loss,
            linewidth=2,
            label="Validation reconstruction loss"
        )

        plt.xlabel("Epoch", fontsize=14)
        plt.ylabel("Reconstruction loss", fontsize=14)

        plt.xticks(fontsize=12)
        plt.yticks(fontsize=12)
        plt.legend(fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(
            os.path.join(out_dir, "training_validation_loss.png"),
            dpi=600,
            bbox_inches="tight"
        )
        plt.close()

    plt.figure(figsize=(7, 5))
    plt.plot(epochs, psnr, linewidth=2)
    plt.xlabel("Epoch", fontsize=14)
    plt.ylabel("Validation PSNR (dB)", fontsize=14)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        os.path.join(out_dir, "val_psnr_curve.png"),
        dpi=600,
        bbox_inches="tight"
    )
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.plot(epochs, ssim, linewidth=2)
    plt.xlabel("Epoch", fontsize=14)
    plt.ylabel("Validation SSIM", fontsize=14)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        os.path.join(out_dir, "val_ssim_curve.png"),
        dpi=600,
        bbox_inches="tight"
    )
    plt.close()

    print("[INFO] Saved convergence plots to", out_dir)


class FastLR_LongHR_Dataset(Dataset):
    def __init__(
        self,
        fast_dir: str,
        long_dir: str,
        slice_ext: str,
        up_factor: int = 1,
        patch_hr: Tuple[int, int, int] = (16, 192, 192),
        samples_per_epoch: int = 2000,
        normalize: str = "zscore",
        augment: bool = True,
        slab_depth: int = 16,
        z_range: Optional[Tuple[int, int]] = None,
        noise_std_range: Tuple[float, float] = (0.0, 0.02),
        noise_prob: float = 0.25,
        gamma_range: Tuple[float, float] = (0.92, 1.12),
        gamma_prob: float = 0.25,
        blur_sigma_range: Tuple[float, float] = (0.0, 0.55),
        blur_prob: float = 0.20,
        full_image: bool = False,
        torch_aug: bool = True,
    ):
        super().__init__()
        self.fast_vol = load_volume_from_folder(fast_dir, slice_ext)
        self.long_vol = load_volume_from_folder(long_dir, slice_ext)

        self.up = 1
        _ = up_factor

        self.patch_hr = patch_hr
        self.samples_per_epoch = samples_per_epoch
        self.normalize = normalize
        self.augment = augment

        self.slab_depth = int(slab_depth)
        self.noise_std_range = noise_std_range
        self.noise_prob = float(noise_prob)

        self.gamma_range = gamma_range
        self.gamma_prob = float(gamma_prob)
        self.blur_sigma_range = blur_sigma_range
        self.blur_prob = float(blur_prob)

        self.full_image = bool(full_image)
        self.torch_aug = bool(torch_aug)

        Df, hf, wf = self.fast_vol.shape
        Dl, Hl, Wl = self.long_vol.shape

        if Df != Dl:
            raise ValueError(f"Depth mismatch: fast D={Df}, long D={Dl}")

        target_H = min(Hl, hf)
        target_W = min(Wl, wf)
        if (Hl != target_H) or (Wl != target_W):
            self.long_vol = center_crop_hw(self.long_vol, target_H, target_W)
            Hl, Wl = self.long_vol.shape[1], self.long_vol.shape[2]
        if (hf != target_H) or (wf != target_W):
            self.fast_vol = center_crop_hw(self.fast_vol, target_H, target_W)
            hf, wf = self.fast_vol.shape[1], self.fast_vol.shape[2]

        self.D, self.H, self.W = Dl, Hl, Wl
        self.h, self.w = hf, wf

        if self.slab_depth <= 0 or self.slab_depth > self.D:
            self.slab_depth = self.D

        pd, ph, pw = self.patch_hr
        if pd <= 0:
            pd = self.slab_depth
        pd = min(pd, self.slab_depth, self.D)

        if self.full_image:
            ph = self.H
            pw = self.W
        else:
            ph = min(max(8, ph), self.H)
            pw = min(max(8, pw), self.W)

        self.patch_hr = (pd, ph, pw)
        self.patch_lr = (pd, ph, pw)

        self.global_mean = float(self.long_vol.mean())
        self.global_std = float(self.long_vol.std()) + 1e-6

        if z_range is None:
            self.z_start, self.z_end = 0, self.D
        else:
            self.z_start = max(0, int(z_range[0]))
            self.z_end = min(self.D, int(z_range[1]))
            if self.z_end <= self.z_start:
                raise ValueError(f"Invalid z_range={z_range} for D={self.D}")

        print("[INFO] FAST volume:", self.fast_vol.shape)
        print("[INFO] LONG volume:", self.long_vol.shape)
        print("[INFO] up_factor:", self.up)
        print("[INFO] PATCH slabs | HR:", self.patch_hr, "LR:", self.patch_lr)
        print("[INFO] z_range:", (self.z_start, self.z_end))
        print("[INFO] full_image:", self.full_image)
        print("[INFO] global_mean/std:", self.global_mean, self.global_std)

    def __len__(self):
        return self.samples_per_epoch

    def _normalize_pair(self, lr: np.ndarray, hr: np.ndarray):
        if self.normalize == "none":
            m, s = 0.0, 1.0
            return lr, hr, m, s
        if self.normalize == "zscore":
            m = self.global_mean
            s = self.global_std
            lr = (lr - m) / s
            hr = (hr - m) / s
            return lr, hr, m, s
        if self.normalize == "minmax":
            lo = float(self.long_vol.min())
            hi = float(self.long_vol.max())
            rng = (hi - lo) + 1e-6
            lr = (lr - lo) / rng
            hr = (hr - lo) / rng
            m, s = lo, rng
            return lr, hr, m, s
        raise ValueError(f"Unknown normalize mode: {self.normalize}")

    @staticmethod
    def _gaussian_kernel_1d_torch(sigma: float, device, dtype, kmax: int = 51) -> torch.Tensor:
        if sigma <= 1e-6:
            return torch.tensor([1.0], device=device, dtype=dtype)
        k = int(max(3, min(kmax, int(round(sigma * 6.0 + 1.0)))))
        if k % 2 == 0:
            k += 1
        rad = k // 2
        coords = torch.arange(k, device=device, dtype=dtype) - rad
        g = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
        g = g / (g.sum() + 1e-12)
        return g

    @staticmethod
    def _gaussian_blur2d_torch(x: torch.Tensor, sigma: float) -> torch.Tensor:
        if sigma <= 1e-6:
            return x
        B, C, H, W = x.shape
        g = FastLR_LongHR_Dataset._gaussian_kernel_1d_torch(sigma, x.device, x.dtype)
        k = int(g.numel())
        rad = k // 2
        g1 = g.view(1, 1, 1, k)
        g2 = g.view(1, 1, k, 1)
        x = F.pad(x, (rad, rad, 0, 0), mode="reflect")
        x = F.conv2d(x, g1.expand(C, 1, 1, k), groups=C)
        x = F.pad(x, (0, 0, rad, rad), mode="reflect")
        x = F.conv2d(x, g2.expand(C, 1, k, 1), groups=C)
        return x

    def _augment_pair_torch(self, lr_t: torch.Tensor, hr_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        k = int(torch.randint(0, 4, (1,)).item())
        lr_t = torch.rot90(lr_t, k, dims=(-2, -1))
        hr_t = torch.rot90(hr_t, k, dims=(-2, -1))

        if float(torch.rand(1).item()) < self.noise_prob:
            ns = float(np.random.uniform(self.noise_std_range[0], self.noise_std_range[1]))
            if ns > 0:
                lr_t = lr_t + torch.randn_like(lr_t) * ns

        if float(torch.rand(1).item()) < self.blur_prob:
            bs = float(np.random.uniform(self.blur_sigma_range[0], self.blur_sigma_range[1]))
            B1, D1, H1, W1 = lr_t.shape
            x = lr_t.reshape(B1 * D1, 1, H1, W1)
            x = self._gaussian_blur2d_torch(x, sigma=bs)
            lr_t = x.reshape(B1, D1, H1, W1)

        if float(torch.rand(1).item()) < self.gamma_prob:
            g = float(np.random.uniform(self.gamma_range[0], self.gamma_range[1]))
            mu_lr = lr_t.mean()
            mu_hr = hr_t.mean()
            lr_t = mu_lr + (lr_t - mu_lr) * g
            hr_t = mu_hr + (hr_t - mu_hr) * g

        return lr_t, hr_t

    def __getitem__(self, idx) -> Dict[str, torch.Tensor]:
        pd, ph, pw = self.patch_hr
        _, lh, lw = self.patch_lr

        z_max = max(self.z_start, self.z_end - pd)
        z0 = np.random.randint(self.z_start, z_max + 1)

        if self.full_image:
            y0 = 0
            x0 = 0
        else:
            y0 = 0 if (self.H <= ph) else np.random.randint(0, self.H - ph + 1)
            x0 = 0 if (self.W <= pw) else np.random.randint(0, self.W - pw + 1)

        hr = self.long_vol[z0:z0 + pd, y0:y0 + ph, x0:x0 + pw]
        lr = self.fast_vol[z0:z0 + pd, y0:y0 + lh, x0:x0 + lw]

        lr, hr, m, s = self._normalize_pair(lr, hr)

        lr_t = torch.from_numpy(lr.astype(np.float32))
        hr_t = torch.from_numpy(hr.astype(np.float32))

        if self.augment:
            if self.torch_aug:
                lr_t, hr_t = self._augment_pair_torch(lr_t[None, ...], hr_t[None, ...])
                lr_t = lr_t.squeeze(0)
                hr_t = hr_t.squeeze(0)
            else:
                k = np.random.randint(0, 4)
                lr = np.rot90(lr, k, axes=(1, 2)).copy()
                hr = np.rot90(hr, k, axes=(1, 2)).copy()
                if np.random.rand() < self.noise_prob:
                    ns = np.random.uniform(self.noise_std_range[0], self.noise_std_range[1])
                    if ns > 0:
                        lr = (lr + np.random.randn(*lr.shape).astype(np.float32) * ns).astype(np.float32)
                lr_t = torch.from_numpy(lr.astype(np.float32))
                hr_t = torch.from_numpy(hr.astype(np.float32))

        lr_t = lr_t[None, ...]
        hr_t = hr_t[None, ...]
        return {"lr": lr_t, "hr": hr_t, "m": torch.tensor(m, dtype=torch.float32), "s": torch.tensor(s, dtype=torch.float32)}


class ValFixedPatches(Dataset):
    def __init__(self, base_ds: FastLR_LongHR_Dataset, n_samples: int = 8):
        self.ds = base_ds
        self.n = n_samples

        self.ds.augment = False

        pd, ph, pw = self.ds.patch_hr
        _, lh, lw = self.ds.patch_lr
        self.items = []

        z_max = max(self.ds.z_start, self.ds.z_end - pd)
        for _ in range(n_samples):
            z0 = np.random.randint(self.ds.z_start, z_max + 1)
            if self.ds.full_image:
                y0, x0 = 0, 0
            else:
                y0 = 0 if (self.ds.H <= ph) else np.random.randint(0, self.ds.H - ph + 1)
                x0 = 0 if (self.ds.W <= pw) else np.random.randint(0, self.ds.W - pw + 1)
            self.items.append((z0, y0, x0))

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        z0, y0, x0 = self.items[idx]
        pd, ph, pw = self.ds.patch_hr
        _, lh, lw = self.ds.patch_lr

        hr = self.ds.long_vol[z0:z0 + pd, y0:y0 + ph, x0:x0 + pw]
        lr = self.ds.fast_vol[z0:z0 + pd, y0:y0 + lh, x0:x0 + lw]

        lr, hr, m, s = self.ds._normalize_pair(lr, hr)

        lr_t = torch.from_numpy(lr[None, ...].astype(np.float32))
        hr_t = torch.from_numpy(hr[None, ...].astype(np.float32))
        return {"lr": lr_t, "hr": hr_t, "m": torch.tensor(m, dtype=torch.float32), "s": torch.tensor(s, dtype=torch.float32)}


def charbonnier3d(a, b, eps: float = 1e-3):
    return torch.sqrt((a - b) * (a - b) + eps * eps).mean()


def sobel_hw(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    B, C, D, H, W = x.shape
    xs = x.permute(0, 2, 1, 3, 4).reshape(B * D, 1, H, W)
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=xs.dtype, device=xs.device).view(1, 1, 3, 3)
    ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=xs.dtype, device=xs.device).view(1, 1, 3, 3)
    gx = F.conv2d(xs, kx, padding=1)
    gy = F.conv2d(xs, ky, padding=1)
    gx = gx.reshape(B, D, 1, H, W).permute(0, 2, 1, 3, 4)
    gy = gy.reshape(B, D, 1, H, W).permute(0, 2, 1, 3, 4)
    return gx, gy


def _ssim_loss_3d_hw(sr: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    B, C, D, H, W = sr.shape
    sr2 = sr.permute(0, 2, 1, 3, 4).reshape(B * D, 1, H, W)
    gt2 = gt.permute(0, 2, 1, 3, 4).reshape(B * D, 1, H, W)

    dr = (gt2.detach().amax(dim=(2, 3), keepdim=True) - gt2.detach().amin(dim=(2, 3), keepdim=True)).clamp_min(1e-6)
    ssim_vals = ssim2d_local_torch_diff(sr2, gt2, data_range=dr)
    return (1.0 - ssim_vals).mean()


def multiscale_recon_losses(sr: torch.Tensor, gt: torch.Tensor, do_multiscale: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    loss_c = charbonnier3d(sr, gt)
    loss_s = _ssim_loss_3d_hw(sr, gt)

    if not do_multiscale:
        return loss_c, loss_s

    sr2 = F.interpolate(sr, scale_factor=(1.0, 0.5, 0.5), mode="trilinear", align_corners=False)
    gt2 = F.interpolate(gt, scale_factor=(1.0, 0.5, 0.5), mode="trilinear", align_corners=False)
    loss_c = loss_c + 0.35 * charbonnier3d(sr2, gt2)
    loss_s = loss_s + 0.35 * _ssim_loss_3d_hw(sr2, gt2)

    sr4 = F.interpolate(sr, scale_factor=(1.0, 0.25, 0.25), mode="trilinear", align_corners=False)
    gt4 = F.interpolate(gt, scale_factor=(1.0, 0.25, 0.25), mode="trilinear", align_corners=False)
    loss_c = loss_c + 0.15 * charbonnier3d(sr4, gt4)
    loss_s = loss_s + 0.15 * _ssim_loss_3d_hw(sr4, gt4)

    return loss_c, loss_s


def _smooth_ramp(epoch: int, start: int, length: int) -> float:
    if epoch < start:
        return 0.0
    if length <= 1:
        return 1.0
    t = (epoch - start) / float(length)
    t = max(0.0, min(1.0, t))
    return float(0.5 - 0.5 * np.cos(np.pi * t))


def _make_train_loader(
    fast_dir: str,
    long_dir: str,
    slice_ext: str,
    up_factor: int,
    patch_hr: Tuple[int, int, int],
    samples_per_epoch: int,
    slab_depth: int,
    z_range: Tuple[int, int],
    batch_size: int,
    device: str,
    full_image: bool,
) -> DataLoader:
    train_ds = FastLR_LongHR_Dataset(
        fast_dir=fast_dir,
        long_dir=long_dir,
        slice_ext=slice_ext,
        up_factor=up_factor,
        patch_hr=patch_hr,
        samples_per_epoch=samples_per_epoch,
        normalize="zscore",
        augment=True,
        slab_depth=slab_depth,
        z_range=z_range,
        noise_std_range=(0.0, 0.006),
        noise_prob=0.15,
        gamma_range=(0.96, 1.06),
        gamma_prob=0.15,
        blur_sigma_range=(0.0, 0.0),
        blur_prob=0.0,
        full_image=full_image,
        torch_aug=True,
    )

    num_workers = 2 if device == "cuda" else 0
    train_dl = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
        persistent_workers=(num_workers > 0),
        prefetch_factor=2 if num_workers > 0 else None,
    )
    return train_dl


def train_sr(
    fast_dir: str,
    long_dir: str,
    slice_ext: str,
    out_dir: str = "./runs_pinn_phys",
    up_factor: int = 1,
    patch_hr: Tuple[int, int, int] = (16, 192, 192),
    samples_per_epoch: int = 2000,
    batch_size: int = 4,
    epochs: int = 80,
    lr: float = 2e-4,
    val_samples: int = 8,
    slab_depth: int = 16,
    fine_tune_full_image_epochs: Optional[int] = None,
    save_vis_every: int = 5,
):
    if os.path.exists(os.path.join(out_dir, "training_history.csv")):
        raise FileExistsError("Training history already exists. Choose a new output directory.")
    os.makedirs(out_dir, exist_ok=True)
    vis_dir = os.path.join(out_dir, "val_vis")
    os.makedirs(vis_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] device = {device}")

    up_factor = 1

    tmp_ds = FastLR_LongHR_Dataset(
        fast_dir=fast_dir,
        long_dir=long_dir,
        slice_ext=slice_ext,
        up_factor=up_factor,
        patch_hr=patch_hr,
        samples_per_epoch=1,
        normalize="zscore",
        augment=False,
        slab_depth=slab_depth,
        z_range=None,
        full_image=True,
        torch_aug=True,
    )
    D = tmp_ds.D
    z_train_end = int(D * 0.70)
    z_val_end = int(D * 0.85)
    train_z = (0, z_train_end)
    val_z = (z_train_end, z_val_end)
    test_z = (z_val_end, D)

    if fine_tune_full_image_epochs is None:
        fine_tune_full_image_epochs = max(1, int(round(epochs * 0.10)))
    fine_tune_full_image_epochs = int(max(1, min(epochs, fine_tune_full_image_epochs)))
    patch_phase_epochs = int(max(1, epochs - fine_tune_full_image_epochs))

    train_dl = _make_train_loader(
        fast_dir=fast_dir,
        long_dir=long_dir,
        slice_ext=slice_ext,
        up_factor=up_factor,
        patch_hr=patch_hr,
        samples_per_epoch=samples_per_epoch,
        slab_depth=slab_depth,
        z_range=train_z,
        batch_size=batch_size,
        device=device,
        full_image=False,
    )

    val_base = FastLR_LongHR_Dataset(
        fast_dir=fast_dir,
        long_dir=long_dir,
        slice_ext=slice_ext,
        up_factor=up_factor,
        patch_hr=patch_hr,
        samples_per_epoch=val_samples,
        normalize="zscore",
        augment=False,
        slab_depth=slab_depth,
        z_range=val_z,
        full_image=True,
        torch_aug=True,
    )
    val_ds = ValFixedPatches(val_base, n_samples=val_samples)
    val_dl = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0, pin_memory=(device == "cuda"))

    test_base = FastLR_LongHR_Dataset(
        fast_dir=fast_dir,
        long_dir=long_dir,
        slice_ext=slice_ext,
        up_factor=up_factor,
        patch_hr=patch_hr,
        samples_per_epoch=val_samples,
        normalize="zscore",
        augment=False,
        slab_depth=slab_depth,
        z_range=test_z,
        full_image=True,
        torch_aug=True,
    )
    test_ds = ValFixedPatches(test_base, n_samples=min(val_samples, 8))
    test_dl = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0, pin_memory=(device == "cuda"))

    G = TransformerSR3D(base=64, up_factor=up_factor, tf_dim=192, tf_depth=6, tf_heads=8, tf_patch=8, tf_win=8).to(device)
    A = ForwardOperatorFastFromLong(up_factor=up_factor, psf_ksize=11, init_sigma=1.2).to(device)

    opt_G = torch.optim.AdamW(list(G.parameters()) + list(A.parameters()), lr=lr, weight_decay=1e-4)
    sched_G = torch.optim.lr_scheduler.CosineAnnealingLR(opt_G, T_max=epochs, eta_min=1e-6)

    use_amp = (device == "cuda")
    scaler_G = torch.amp.GradScaler("cuda", enabled=use_amp)

    ema = EMA(G, decay=0.999)

    metrics_csv = os.path.join(out_dir, "training_history.csv")
    if not os.path.exists(metrics_csv):
        with open(metrics_csv, "w", encoding="utf-8") as f:
            f.write("epoch,train_loss,val_loss,psnr,ssim,lr\n")

    best_psnr = -1e9
    best_ckpt_path = os.path.join(out_dir, "sr_best.pt")

    w_pix = 1.00
    w_ssim = 0.15
    w_phys_nll = 0.80
    w_beer = 0.25
    w_psf_smooth = 0.02

    w_A_gain = 0.02
    w_A_bias = 0.02

    step = 0
    for epoch in range(1, epochs + 1):
        if epoch == patch_phase_epochs + 1:
            train_dl = _make_train_loader(
                fast_dir=fast_dir,
                long_dir=long_dir,
                slice_ext=slice_ext,
                up_factor=up_factor,
                patch_hr=patch_hr,
                samples_per_epoch=samples_per_epoch,
                slab_depth=slab_depth,
                z_range=train_z,
                batch_size=batch_size,
                device=device,
                full_image=True,
            )

        G.train()
        A.train()

        running = 0.0
        epoch_loss_sum = 0.0
        epoch_loss_count = 0

        epoch_recon_loss_sum = 0.0
        epoch_recon_loss_count = 0

        ramp_ssim = _smooth_ramp(epoch, start=1, length=10)
        ramp_phys = _smooth_ramp(epoch, start=6, length=20)

        running_pix = 0.0
        running_phys = 0.0
        running_beer = 0.0

        for batch in train_dl:
            lr_in = batch["lr"].to(device, non_blocking=True)
            hr_gt = batch["hr"].to(device, non_blocking=True)

            opt_G.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                sr = G(lr_in)

                loss_pix, loss_ssim = multiscale_recon_losses(sr, hr_gt, do_multiscale=False)

                sr_mu = F.softplus(sr)
                lr_mu_obs = F.softplus(lr_in)

                lr_hw = (lr_in.shape[-2], lr_in.shape[-1])
                lr_mu_pred = A.apply_mu(sr_mu, lr_hw=lr_hw)

                loss_phys_nll = A.nll_gauss(lr_mu_pred, lr_mu_obs)
                loss_phys_nll = loss_phys_nll.clamp(0.0, 5.0)  # stabilize NLL influence (non-negative + capped)

                loss_beer = A.beer_consistency(lr_mu_pred, lr_mu_obs)
                loss_beer = loss_beer.clamp(0.0, 0.25)  # cap beer loss to avoid dominating early

                k = A.psf.kernel()
                kx = (k[:, 1:] - k[:, :-1]).abs().mean()
                ky = (k[1:, :] - k[:-1, :]).abs().mean()
                loss_psf_smooth = kx + ky

                gain_eff = A.gain_eff()
                bias_eff = A.bias_eff()
                loss_A_gain = (gain_eff - 1.0).pow(2).mean()
                loss_A_bias = (bias_eff - 0.0).pow(2).mean()

                loss = (
                    w_pix * loss_pix +
                    (w_ssim * ramp_ssim) * loss_ssim +
                    (w_phys_nll * ramp_phys) * loss_phys_nll +  # use ramp_phys
                    (w_beer * ramp_phys) * loss_beer +          # use ramp_phys
                    w_psf_smooth * loss_psf_smooth +
                    (w_A_gain * ramp_phys) * loss_A_gain +      # anchor during phys ramp
                    (w_A_bias * ramp_phys) * loss_A_bias        # anchor during phys ramp
                )

            scaler_G.scale(loss).backward()
            scaler_G.unscale_(opt_G)
            torch.nn.utils.clip_grad_norm_(list(G.parameters()) + list(A.parameters()), max_norm=1.0)
            scaler_G.step(opt_G)
            scaler_G.update()
            ema.update(G)

            step += 1
            running += float(loss.detach().cpu())
            running_pix += float(loss_pix.detach().cpu())
            running_phys += float(loss_phys_nll.detach().cpu())
            running_beer += float(loss_beer.detach().cpu())
            epoch_loss_sum += float(loss.detach().cpu())
            epoch_loss_count += 1
            train_recon_loss = (
                w_pix * loss_pix +
                w_ssim * loss_ssim
            )

            epoch_recon_loss_sum += float(train_recon_loss.detach().cpu())
            epoch_recon_loss_count += 1

            if step % 50 == 0:
                s0, s1 = A.noise_sigmas()
                gain_eff_print = float(A.gain_eff().detach().cpu())
                bias_eff_print = float(A.bias_eff().detach().cpu())
                A_train_flag = 1 if A.training else 0  # print flag to match your log style
                print(
                    f"epoch {epoch:03d} step {step:06d} | train loss {running/50:.4f} "
                    f"| ramp {ramp_phys:.3f} | A_train {A_train_flag} "
                    f"| A_gain {gain_eff_print:.3f} | A_bias {bias_eff_print:.3f} "
                    f"| A_sigma0 {float(s0.detach().cpu()):.4f} | A_sigma1 {float(s1.detach().cpu()):.4f} "
                    f"| L_pix {running_pix/50:.4f} | L_phys {running_phys/50:.4f} | L_beer {running_beer/50:.4f}"
                )
                running = 0.0
                running_pix = 0.0
                running_phys = 0.0
                running_beer = 0.0


        mean_train_loss = (
            epoch_recon_loss_sum / max(epoch_recon_loss_count, 1)
        )

        sched_G.step()

        G.eval()
        A.eval()
        psnrs, ssims = [], []
        val_losses = []
        ema.apply_shadow(G)

        with torch.no_grad():
            for i, vb in enumerate(val_dl):
                lr_in = vb["lr"].to(device)
                hr_gt = vb["hr"].to(device)

                sr = G(lr_in)

                loss_pix_val, loss_ssim_val = multiscale_recon_losses(
                    sr, hr_gt, do_multiscale=False
                )

                val_loss = (
                    w_pix * loss_pix_val +
                    w_ssim * loss_ssim_val
                )

                val_losses.append(float(val_loss.detach().cpu()))

                lr_np = tensor_to_numpy(lr_in)
                sr_np = tensor_to_numpy(sr)
                gt_np = tensor_to_numpy(hr_gt)

                m = float(vb["m"].item())
                s = float(vb["s"].item())
                sr_np = sr_np * s + m
                gt_np = gt_np * s + m
                lr_np = lr_np * s + m

                psnr_i, ssim_i = compute_psnr_ssim_3d(sr_np, gt_np)
                psnrs.append(psnr_i)
                ssims.append(ssim_i)

                if (save_vis_every > 0) and (epoch % save_vis_every == 0) and (i < 3):
                    out_img = os.path.join(vis_dir, f"epoch_{epoch:03d}_ex_{i:02d}.png")
                    title = f"epoch {epoch:03d} | PSNR {psnr_i:.2f} dB | SSIM {ssim_i:.4f}"
                    save_triplet_row_png(lr_np, sr_np, gt_np, out_img, title=title)

        ema.restore(G)

        mean_psnr = float(np.mean(psnrs)) if psnrs else 0.0
        mean_ssim = float(np.mean(ssims)) if ssims else 0.0
        mean_val_loss = float(np.mean(val_losses)) if val_losses else 0.0

        s0, s1 = A.noise_sigmas()
        gain_eff_val = float(A.gain_eff().detach().cpu())
        bias_eff_val = float(A.bias_eff().detach().cpu())
        print(
            f"[VAL] epoch {epoch:03d} "
            f"| train loss {mean_train_loss:.6f} "
            f"| val loss {mean_val_loss:.6f} "
            f"| PSNR {mean_psnr:.2f} dB "
            f"| SSIM {mean_ssim:.4f} "
            f"| A_gain {gain_eff_val:.3f} "
            f"| A_bias {bias_eff_val:.3f} "
            f"| A_sigma0 {float(s0.detach().cpu()):.4f} "
            f"| A_sigma1 {float(s1.detach().cpu()):.4f}"
        )

        current_lr = opt_G.param_groups[0]["lr"]

        with open(metrics_csv, "a", encoding="utf-8") as f:
            f.write(
                f"{epoch},"
                f"{mean_train_loss:.8f},"
                f"{mean_val_loss:.8f},"
                f"{mean_psnr:.6f},"
                f"{mean_ssim:.6f},"
                f"{current_lr:.10e}\n"
            )

        ckpt_path = os.path.join(out_dir, f"sr_epoch_{epoch:03d}.pt")
        torch.save(
            {
                "epoch": epoch,
                "G": G.state_dict(),
                "G_ema": ema.shadow,
                "A": A.state_dict(),
                "opt_G": opt_G.state_dict(),
                "splits": {"train_z": train_z, "val_z": val_z, "test_z": test_z},
                "slab_depth": slab_depth,
                "patch_hr": patch_hr,
                "norm": {"mode": "zscore", "mean": float(tmp_ds.global_mean), "std": float(tmp_ds.global_std)},
                "train_curriculum": {
                    "patch_phase_epochs": patch_phase_epochs,
                    "fine_tune_full_image_epochs": fine_tune_full_image_epochs,
                },
                "up_factor": int(up_factor),
            },
            ckpt_path
        )
        print(f"[INFO] saved: {ckpt_path}")

        if mean_psnr > best_psnr:
            best_psnr = mean_psnr
            torch.save(
                {
                    "epoch": epoch,
                    "G": G.state_dict(),
                    "G_ema": ema.shadow,
                    "A": A.state_dict(),
                    "opt_G": opt_G.state_dict(),
                    "splits": {"train_z": train_z, "val_z": val_z, "test_z": test_z},
                    "slab_depth": slab_depth,
                    "patch_hr": patch_hr,
                    "norm": {"mode": "zscore", "mean": float(tmp_ds.global_mean), "std": float(tmp_ds.global_std)},
                    "train_curriculum": {
                        "patch_phase_epochs": patch_phase_epochs,
                        "fine_tune_full_image_epochs": fine_tune_full_image_epochs,
                    },
                    "up_factor": int(up_factor),
                },
                best_ckpt_path
            )
            print(f"[INFO] saved BEST: {best_ckpt_path} | PSNR={best_psnr:.2f}")

        G.eval()
        psnrs_t, ssims_t = [], []
        with torch.no_grad():
            for vb in test_dl:
                lr_in = vb["lr"].to(device)
                hr_gt = vb["hr"].to(device)
                sr = G(lr_in)

                sr_np = tensor_to_numpy(sr)
                gt_np = tensor_to_numpy(hr_gt)

                m = float(vb["m"].item())
                s = float(vb["s"].item())
                sr_np = sr_np * s + m
                gt_np = gt_np * s + m

                p, ss = compute_psnr_ssim_3d(sr_np, gt_np)
                psnrs_t.append(p)
                ssims_t.append(ss)

        if psnrs_t:
            print(f"[TEST] epoch {epoch:03d} | PSNR {float(np.mean(psnrs_t)):.2f} dB | SSIM {float(np.mean(ssims_t)):.4f}")

    plot_metrics_csv(metrics_csv, out_dir)
    print("[DONE] Training complete.")


def main():
    parser = argparse.ArgumentParser(description="Train InSituRes on paired TIFF stacks.")
    parser.add_argument("--fast-dir", required=True, help="Fast acquisition slice directory")
    parser.add_argument("--long-dir", required=True, help="Long acquisition reference slice directory")
    parser.add_argument("--out-dir", default="runs/insitures", help="New training output directory")
    parser.add_argument("--slice-ext", default=".tif")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--samples-per-epoch", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--val-samples", type=int, default=8)
    parser.add_argument("--slab-depth", type=int, default=16)
    parser.add_argument("--patch-size", type=int, default=192)
    parser.add_argument("--fine-tune-epochs", type=int, default=None)
    parser.add_argument("--save-vis-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    set_seed(args.seed)
    train_sr(
        fast_dir=args.fast_dir,
        long_dir=args.long_dir,
        slice_ext=args.slice_ext,
        out_dir=args.out_dir,
        up_factor=1,
        patch_hr=(args.slab_depth, args.patch_size, args.patch_size),
        samples_per_epoch=args.samples_per_epoch,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        val_samples=args.val_samples,
        slab_depth=args.slab_depth,
        fine_tune_full_image_epochs=args.fine_tune_epochs,
        save_vis_every=args.save_vis_every,
    )


if __name__ == "__main__":
    main()
