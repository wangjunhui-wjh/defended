import io
import time

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF


def calculate_psnr(img1, img2, eps=1e-8):
    mse = torch.mean((img1 - img2) ** 2)
    if mse <= eps:
        return torch.tensor(100.0, device=img1.device)
    return 20.0 * torch.log10(1.0 / torch.sqrt(mse))


def cosine_similarity_features(model, img_a, img_b):
    with torch.no_grad():
        feat_a = model(img_a)
        feat_b = model(img_b)
    return F.cosine_similarity(feat_a.flatten(1), feat_b.flatten(1)).mean().item()


def apply_real_jpeg(tensor, quality=75):
    # tensor: [B, 3, H, W] in [0, 1]
    imgs = []
    for img in tensor:
        pil = TF.to_pil_image(img.cpu())
        buffer = io.BytesIO()
        pil.save(buffer, format="JPEG", quality=int(quality))
        buffer.seek(0)
        pil_reloaded = Image.open(buffer).convert("RGB")
        imgs.append(TF.to_tensor(pil_reloaded))
    return torch.stack(imgs, dim=0).to(tensor.device)


def apply_gaussian_blur(tensor, kernel_size=3, sigma=1.0):
    return TF.gaussian_blur(tensor, kernel_size=kernel_size, sigma=sigma)


def measure_time(fn, warmup=1, repeats=3):
    for _ in range(warmup):
        fn()
    start = time.time()
    for _ in range(repeats):
        fn()
    end = time.time()
    return (end - start) / max(1, repeats)
