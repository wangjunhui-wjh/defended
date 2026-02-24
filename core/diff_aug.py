import torch
import torch.nn as nn
import torch.nn.functional as F


class DiffJPEG(nn.Module):
    """简化的可微分JPEG模拟 (基于频域平滑的近似)"""
    def __init__(self, quality=75):
        super(DiffJPEG, self).__init__()
        self.quality = quality

    def forward(self, x):
        if self.quality >= 100:
            return x
        # 模拟压缩引起的量化损失和边缘平滑
        # 使用随机噪声和高斯模糊的组合来模拟JPEG指纹
        noise_level = (1 - self.quality / 100.0) * 0.05
        noise = torch.randn_like(x) * noise_level
        
        # 模拟 8x8 块效应的简单方式（降采样再上采样）
        orig_size = x.shape[-2:]
        down_size = (orig_size[0] // 2, orig_size[1] // 2)
        x_compressed = F.interpolate(x, size=down_size, mode='bilinear', align_corners=False)
        x_recovered = F.interpolate(x_compressed, size=orig_size, mode='bilinear', align_corners=False)
        
        return torch.clamp(x_recovered + noise, 0, 1)


class DiffNLM(nn.Module):
    """
    Differentiable approximation of NLM-like denoising.
    Uses local smoothing + residual shrinkage to mimic denoise behavior.
    """
    def __init__(self, kernel_size=3, strength=0.15):
        super().__init__()
        self.kernel_size = kernel_size
        self.strength = strength

    def forward(self, x):
        k = self.kernel_size
        # Local mean as a differentiable denoise proxy.
        smooth = F.avg_pool2d(x, kernel_size=k, stride=1, padding=k // 2)
        residual = x - smooth
        # Shrink residual magnitude to simulate denoising.
        denoised = smooth + (1.0 - self.strength) * residual
        return torch.clamp(denoised, 0, 1)


class DiffBlur(nn.Module):
    def __init__(self, kernel_size=3, sigma=1.0):
        super(DiffBlur, self).__init__()
        self.kernel_size = kernel_size
        self.sigma = sigma

    def forward(self, x):
        # 简单的高斯模糊近似
        channels = x.shape[1]
        kernel = self._gaussian_kernel(self.kernel_size, self.sigma, channels).to(x.device)
        padding = self.kernel_size // 2
        return F.conv2d(x, kernel, padding=padding, groups=channels)

    def _gaussian_kernel(self, kernel_size, sigma, channels):
        x = torch.arange(kernel_size).float() - kernel_size // 2
        gauss = torch.exp(-x.pow(2) / (2 * sigma ** 2))
        kernel = gauss / gauss.sum()
        kernel_2d = kernel.unsqueeze(1) * kernel.unsqueeze(0)
        return kernel_2d.expand(channels, 1, kernel_size, kernel_size)

class AugmentationPool(nn.Module):
    """专利权利要求中的变换池：引入可微分变换以增强抗干扰能力"""
    def __init__(self):
        super().__init__()
        self.augs = nn.ModuleList([
            DiffJPEG(quality=75),
            DiffJPEG(quality=50),
            DiffNLM(kernel_size=3, strength=0.20),
            DiffNLM(kernel_size=5, strength=0.30),
            DiffBlur(kernel_size=3, sigma=0.5),
            nn.Identity()
        ])

    def forward(self, x):
        # 随机选择一种变换应用于当前批次，增加防御的覆盖面
        idx = torch.randint(0, len(self.augs), (1,)).item()
        return self.augs[idx](x)
