from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models import AutoencoderKL
from torchvision.models import ResNet50_Weights, ViT_B_16_Weights, resnet50, vit_b_16


def _imagenet_normalize(x):
    mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


class VisionProxy(nn.Module):
    def __init__(self, model, input_size=224, normalize=True):
        super().__init__()
        self.model = model
        self.input_size = input_size
        self.normalize = normalize

    def forward(self, x):
        if self.input_size is not None and x.shape[-2:] != (self.input_size, self.input_size):
            x = F.interpolate(
                x, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False
            )
        if self.normalize:
            x = _imagenet_normalize(x)
        return self.model(x)


class VAEProxy(nn.Module):
    def __init__(self, model_id="runwayml/stable-diffusion-v1-5"):
        super().__init__()
        self._source = str(model_id)
        vae = self._load_vae(model_id)
        self.encoder = vae.encoder
        self.config = vae.config

    @staticmethod
    def _load_vae(model_id):
        path = Path(str(model_id))
        if not path.exists():
            # Hugging Face repo id: load VAE from subfolder.
            return AutoencoderKL.from_pretrained(str(model_id), subfolder="vae")

        # Local VAE-only directory (contains config + weights directly).
        if (path / "config.json").exists():
            return AutoencoderKL.from_pretrained(str(path))

        # Local Diffusers pipeline directory (contains vae/ subfolder).
        if (path / "vae" / "config.json").exists():
            return AutoencoderKL.from_pretrained(str(path), subfolder="vae")

        raise FileNotFoundError(
            f"Invalid VAE source: {path}. Expected local VAE dir with `config.json`, "
            "or Diffusers pipeline dir with `vae/config.json`."
        )

    def forward(self, x):
        # Map [0,1] images to the VAE input range [-1,1].
        x = x * 2.0 - 1.0
        return self.encoder(x)


def get_heterogeneous_proxy_ensemble(device="cuda", vae_model_id="runwayml/stable-diffusion-v1-5"):
    """
    Instantiate heterogeneous proxy models for transfer-oriented perturbation optimization.
    """
    res_model = VisionProxy(
        resnet50(weights=ResNet50_Weights.IMAGENET1K_V1).to(device).eval(),
        input_size=224,
        normalize=True,
    ).to(device).eval()

    vit_model = VisionProxy(
        vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1).to(device).eval(),
        input_size=224,
        normalize=True,
    ).to(device).eval()

    vae_model = VAEProxy(model_id=vae_model_id).to(device).eval()

    for m in [res_model, vit_model, vae_model]:
        for param in m.parameters():
            param.requires_grad = False

    return [res_model, vit_model, vae_model]
