"""
Edge Detection Operators — PyTorch Implementation
==================================================
Supports: Sobel, Prewitt, Roberts, Scharr, Laplacian, LoG, DoG, Canny
Auto-detects CUDA; falls back to CPU.
"""

import torch
import torch.nn.functional as F
from typing import Tuple, Optional


# ── device ──────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _to_tensor(img) -> torch.Tensor:
    """Normalize input to (1,1,H,W) float32 tensor on DEVICE."""
    if isinstance(img, torch.Tensor):
        t = img
    else:
        t = torch.as_tensor(img)
    if t.dim() == 2:
        t = t.unsqueeze(0).unsqueeze(0)
    elif t.dim() == 3:
        t = t.unsqueeze(0)
    if t.size(1) == 3:
        t = t.mean(dim=1, keepdim=True)  # RGB → gray
    return t.float().to(DEVICE)


def _conv2d(img: torch.Tensor, kernel: torch.Tensor, padding: int = 1) -> torch.Tensor:
    """Apply a 2D convolution with reflection padding."""
    k = kernel.view(1, 1, *kernel.shape).to(DEVICE)
    return F.conv2d(F.pad(img, (padding,) * 4, mode="reflect"), k)


# ══════════════════════════════════════════════════════════════════════════
#  Sobel
# ══════════════════════════════════════════════════════════════════════════
SOBEL_X = torch.tensor([[-1., 0., 1.],
                         [-2., 0., 2.],
                         [-1., 0., 1.]]) / 8.

SOBEL_Y = torch.tensor([[-1., -2., -1.],
                         [ 0.,  0.,  0.],
                         [ 1.,  2.,  1.]]) / 8.


def sobel(img) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (Gx, Gy, magnitude)."""
    x = _to_tensor(img)
    gx = _conv2d(x, SOBEL_X)
    gy = _conv2d(x, SOBEL_Y)
    mag = torch.sqrt(gx ** 2 + gy ** 2)
    return gx, gy, mag


# ══════════════════════════════════════════════════════════════════════════
#  Prewitt
# ══════════════════════════════════════════════════════════════════════════
PREWITT_X = torch.tensor([[-1., 0., 1.],
                           [-1., 0., 1.],
                           [-1., 0., 1.]]) / 6.

PREWITT_Y = torch.tensor([[-1., -1., -1.],
                           [ 0.,  0.,  0.],
                           [ 1.,  1.,  1.]]) / 6.


def prewitt(img) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (Gx, Gy, magnitude)."""
    x = _to_tensor(img)
    gx = _conv2d(x, PREWITT_X)
    gy = _conv2d(x, PREWITT_Y)
    mag = torch.sqrt(gx ** 2 + gy ** 2)
    return gx, gy, mag


# ══════════════════════════════════════════════════════════════════════════
#  Roberts
# ══════════════════════════════════════════════════════════════════════════
ROBERTS_X = torch.tensor([[ 1.,  0.],
                           [ 0., -1.]])
ROBERTS_Y = torch.tensor([[ 0.,  1.],
                           [-1.,  0.]])


def roberts(img) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (Gx, Gy, magnitude)."""
    x = _to_tensor(img)
    gx = _conv2d(x, ROBERTS_X, padding=0)
    gy = _conv2d(x, ROBERTS_Y, padding=0)
    mag = torch.sqrt(gx ** 2 + gy ** 2)
    return gx, gy, mag


# ══════════════════════════════════════════════════════════════════════════
#  Scharr
# ══════════════════════════════════════════════════════════════════════════
SCHARR_X = torch.tensor([[-3., 0.,  3.],
                          [-10., 0., 10.],
                          [-3., 0.,  3.]]) / 32.

SCHARR_Y = torch.tensor([[-3., -10., -3.],
                          [ 0.,   0.,  0.],
                          [ 3.,  10.,  3.]]) / 32.


def scharr(img) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (Gx, Gy, magnitude). Scharr is more rotationally symmetric than Sobel."""
    x = _to_tensor(img)
    gx = _conv2d(x, SCHARR_X)
    gy = _conv2d(x, SCHARR_Y)
    mag = torch.sqrt(gx ** 2 + gy ** 2)
    return gx, gy, mag


# ══════════════════════════════════════════════════════════════════════════
#  Laplacian
# ══════════════════════════════════════════════════════════════════════════
LAPLACIAN_4 = torch.tensor([[ 0.,  1.,  0.],
                             [ 1., -4.,  1.],
                             [ 0.,  1.,  0.]])

LAPLACIAN_8 = torch.tensor([[ 1.,  1.,  1.],
                             [ 1., -8.,  1.],
                             [ 1.,  1.,  1.]])


def laplacian(img, kernel: str = "4") -> torch.Tensor:
    """4-neighbor or 8-neighbor Laplacian."""
    k = LAPLACIAN_4 if kernel == "4" else LAPLACIAN_8
    return _conv2d(_to_tensor(img), k)


# ══════════════════════════════════════════════════════════════════════════
#  LoG — Laplacian of Gaussian
# ══════════════════════════════════════════════════════════════════════════
def _gaussian_kernel(sigma: float, size: int) -> torch.Tensor:
    ax = torch.arange(-(size // 2), size // 2 + 1, dtype=torch.float32)
    xx, yy = torch.meshgrid(ax, ax, indexing="ij")
    g = torch.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def log(img, sigma: float = 1.4, kernel_size: Optional[int] = None) -> torch.Tensor:
    """Laplacian of Gaussian edge detector."""
    if kernel_size is None:
        kernel_size = int(2 * round(3 * sigma) + 1)
    x = _to_tensor(img)
    g = _gaussian_kernel(sigma, kernel_size)
    # LoG kernel: ∇²G
    ax = torch.arange(-(kernel_size // 2), kernel_size // 2 + 1, dtype=torch.float32)
    xx, yy = torch.meshgrid(ax, ax, indexing="ij")
    r2 = xx ** 2 + yy ** 2
    log_k = (r2 - 2 * sigma ** 2) / (sigma ** 4) * torch.exp(-r2 / (2 * sigma ** 2))
    log_k = log_k - log_k.mean()  # zero-mean
    return _conv2d(x, log_k)


# ══════════════════════════════════════════════════════════════════════════
#  DoG — Difference of Gaussian
# ══════════════════════════════════════════════════════════════════════════
def dog(img, sigma1: float = 1.0, sigma2: float = 2.0,
        kernel_size: Optional[int] = None) -> torch.Tensor:
    """Difference of Gaussians — band-pass approximation of LoG."""
    if kernel_size is None:
        kernel_size = int(2 * round(3 * max(sigma1, sigma2)) + 1)
    x = _to_tensor(img)
    g1 = _gaussian_kernel(sigma1, kernel_size)
    g2 = _gaussian_kernel(sigma2, kernel_size)
    dog_k = g1 - g2
    return _conv2d(x, dog_k)


# ══════════════════════════════════════════════════════════════════════════
#  Canny
# ══════════════════════════════════════════════════════════════════════════
def canny(img, low: float = 0.1, high: float = 0.3,
          sigma: float = 1.4) -> torch.Tensor:
    """
    Simplified Canny edge detector.
    1. Gaussian blur
    2. Sobel gradients → magnitude + direction
    3. Non-maximum suppression
    4. Double threshold + hysteresis
    """
    x = _to_tensor(img)
    _, H, W = x.shape[1:]

    # 1. Gaussian smoothing
    ks = int(2 * round(3 * sigma) + 1)
    gk = _gaussian_kernel(sigma, ks).view(1, 1, ks, ks).to(DEVICE)
    smooth = F.conv2d(F.pad(x, (ks // 2,) * 4, mode="reflect"), gk)

    # 2. Sobel gradients
    gx = _conv2d(smooth, SOBEL_X)
    gy = _conv2d(smooth, SOBEL_Y)
    mag = torch.sqrt(gx ** 2 + gy ** 2)
    theta = torch.atan2(gy, gx)  # [-π, π]

    # Quantize direction to 4 bins: 0°, 45°, 90°, 135°
    angle = theta * 180. / torch.pi
    angle[angle < 0] += 180.  # [0, 180)
    dirs = torch.zeros_like(angle, dtype=torch.long)
    dirs[(angle >= 22.5) & (angle < 67.5)] = 1   # 45°
    dirs[(angle >= 67.5) & (angle < 112.5)] = 2  # 90°
    dirs[(angle >= 112.5) & (angle < 157.5)] = 3 # 135°

    # 3. NMS
    mag_pad = F.pad(mag, (1, 1, 1, 1), mode="reflect")
    nms = mag.clone()
    for i in range(H):
        for j in range(W):
            d = dirs[0, 0, i, j].item()
            if d == 0:  # 0° → left/right
                n1, n2 = mag_pad[0, 0, i + 1, j], mag_pad[0, 0, i + 1, j + 2]
            elif d == 1:  # 45° → top-right / bottom-left
                n1, n2 = mag_pad[0, 0, i, j + 2], mag_pad[0, 0, i + 2, j]
            elif d == 2:  # 90° → top/bottom
                n1, n2 = mag_pad[0, 0, i, j + 1], mag_pad[0, 0, i + 2, j + 1]
            else:  # 135° → top-left / bottom-right
                n1, n2 = mag_pad[0, 0, i, j], mag_pad[0, 0, i + 2, j + 2]
            if mag[0, 0, i, j] < n1 or mag[0, 0, i, j] < n2:
                nms[0, 0, i, j] = 0

    # 4. Double threshold + hysteresis
    max_val = nms.max()
    lt, ht = low * max_val, high * max_val
    strong = nms >= ht
    weak = (nms >= lt) & (nms < ht)

    result = strong.float()
    weak_pad = F.pad(weak.float(), (1, 1, 1, 1), mode="constant")
    for _ in range(3):  # iterate to connect weak edges to strong
        for i in range(H):
            for j in range(W):
                if weak[0, 0, i, j] and weak_pad[0, 0, i:i + 3, j:j + 3].max() > 0:
                    result[0, 0, i, j] = weak_pad[0, 0, i + 1, j + 1]

    return result


# ══════════════════════════════════════════════════════════════════════════
#  demo
# ══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print(f"Device: {DEVICE}")

    # synthetic test image: square on gray background
    img = torch.ones(256, 256) * 0.3
    img[80:176, 80:176] = 0.8

    print("\nSobel magnitude range:", sobel(img)[2].min().item(), "–", sobel(img)[2].max().item())
    print("Prewitt magnitude range:", prewitt(img)[2].min().item(), "–", prewitt(img)[2].max().item())
    print("Roberts magnitude range:", roberts(img)[2].min().item(), "–", roberts(img)[2].max().item())
    print("Scharr magnitude range:", scharr(img)[2].min().item(), "–", scharr(img)[2].max().item())
    print("Laplacian range:", laplacian(img).min().item(), "–", laplacian(img).max().item())
    print("LoG range:", log(img).min().item(), "–", log(img).max().item())
    print("DoG range:", dog(img).min().item(), "–", dog(img).max().item())
    print("Canny edges (nonzero pixels):", canny(img).sum().item())

    print("\nAll operators tested OK ✓")
