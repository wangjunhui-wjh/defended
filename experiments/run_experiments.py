import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision.models import vgg16, VGG16_Weights

import sys
import os

sys.path.append(os.getcwd())

from core.defense import AntiInterferenceDefense
from core.proxy_models import VAEProxy, get_heterogeneous_proxy_ensemble
from utils.dataset_utils import (
    build_imagefolder_subset,
    build_loader,
    build_dummy_loader,
)
from utils.metrics import (
    apply_real_jpeg,
    apply_gaussian_blur,
    calculate_psnr,
    cosine_similarity_features,
    measure_time,
)


class StyleProxy(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features
        self.slice = nn.Sequential(*list(vgg.children())[:16]).eval()

    def forward(self, x):
        feats = self.slice(x)
        b, c, h, w = feats.shape
        feats = feats.view(b, c, h * w)
        gram = torch.bmm(feats, feats.transpose(1, 2)) / (c * h * w)
        return gram.view(b, -1)


def _save_tensor_image(tensor, path):
    from torchvision.utils import save_image

    path.parent.mkdir(parents=True, exist_ok=True)
    save_image(tensor, str(path))


def experiment_1_robustness(loader, device, results_dir, steps, eps, proxy_vae_model):
    proxies = get_heterogeneous_proxy_ensemble(device, vae_model_id=proxy_vae_model)
    defense = AntiInterferenceDefense(proxies, device)
    jpeg_qualities = [75, 50, 30]
    blur_kernels = [3, 5]

    results = []
    for batch_idx, (images, _) in enumerate(loader):
        images = images.to(device)
        adv = defense.generate_perturbation(images, steps=steps, eps=eps)
        psnr_val = calculate_psnr(images, adv).item()

        for q in jpeg_qualities:
            for k in blur_kernels:
                interfered = apply_real_jpeg(adv, quality=q)
                interfered = apply_gaussian_blur(interfered, kernel_size=k, sigma=1.0)
                ism = cosine_similarity_features(proxies[0], images, interfered)
                results.append(
                    {
                        "batch": batch_idx,
                        "jpeg_q": q,
                        "blur_k": k,
                        "psnr": psnr_val,
                        "ism": ism,
                    }
                )

        if batch_idx == 0:
            _save_tensor_image(adv, results_dir / "exp1_defended_sample.png")
    return results


def experiment_2_transfer(loader, device, results_dir, steps, eps, holdout_model_id, proxy_vae_model):
    sd_only = [VAEProxy(model_id=proxy_vae_model).to(device).eval()]
    ensemble = get_heterogeneous_proxy_ensemble(device, vae_model_id=proxy_vae_model)
    holdout = VAEProxy(model_id=holdout_model_id).to(device).eval()

    for m in sd_only + ensemble + [holdout]:
        for p in m.parameters():
            p.requires_grad = False

    defense_sd = AntiInterferenceDefense(sd_only, device)
    defense_ens = AntiInterferenceDefense(ensemble, device)

    results = []
    for batch_idx, (images, _) in enumerate(loader):
        images = images.to(device)
        adv_sd = defense_sd.generate_perturbation(images, steps=steps, eps=eps)
        adv_ens = defense_ens.generate_perturbation(images, steps=steps, eps=eps)

        ism_sd = cosine_similarity_features(holdout, images, adv_sd)
        ism_ens = cosine_similarity_features(holdout, images, adv_ens)

        results.append(
            {
                "batch": batch_idx,
                "ism_sd_only": ism_sd,
                "ism_ensemble": ism_ens,
            }
        )

        if batch_idx == 0:
            _save_tensor_image(adv_sd, results_dir / "exp2_sd_only_sample.png")
            _save_tensor_image(adv_ens, results_dir / "exp2_ensemble_sample.png")

    return results


def experiment_3_style(loader, device, results_dir, steps, eps):
    style_proxy = StyleProxy().to(device).eval()
    for p in style_proxy.parameters():
        p.requires_grad = False
    defense = AntiInterferenceDefense([style_proxy], device)

    results = []
    for batch_idx, (images, _) in enumerate(loader):
        images = images.to(device)
        adv = defense.generate_perturbation(images, steps=steps, eps=eps)
        style_dist = cosine_similarity_features(style_proxy, images, adv)
        psnr_val = calculate_psnr(images, adv).item()

        results.append(
            {
                "batch": batch_idx,
                "style_similarity": style_dist,
                "psnr": psnr_val,
            }
        )

        if batch_idx == 0:
            _save_tensor_image(adv, results_dir / "exp3_style_defended_sample.png")
    return results


def experiment_4_system_perf(device, steps, eps, image_size, results_dir, proxy_vae_model):
    dummy = torch.rand((1, 3, image_size, image_size), device=device)
    proxies = get_heterogeneous_proxy_ensemble(device, vae_model_id=proxy_vae_model)
    defense = AntiInterferenceDefense(proxies, device)

    def _run():
        defense.generate_perturbation(dummy, steps=steps, eps=eps)

    avg_time = measure_time(_run, warmup=1, repeats=2)

    mem = None
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        _run()
        mem = torch.cuda.max_memory_allocated() / (1024 ** 3)

    results = {
        "avg_time_sec": avg_time,
        "peak_memory_gb": mem,
    }

    (results_dir / "exp4_perf.txt").write_text(
        f"avg_time_sec: {avg_time:.4f}\npeak_memory_gb: {mem}\n",
        encoding="utf-8",
    )
    return results


def _write_results(results, path):
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")


def _is_vae_source(path):
    path = Path(path)
    # Accept either a full Diffusers pipeline dir or a VAE-only subdirectory.
    return (path / "vae" / "config.json").exists() or (path / "config.json").exists()


def _select_local_models():
    # Priority: explicit split dirs > legacy single dir
    candidates = {
        "proxy_default": [Path("models_sd15"), Path("models_sd15") / "vae", Path("models")],
        "holdout_default": [Path("models_sd2"), Path("models_sd2") / "vae", Path("models")],
    }
    selected = {}
    for key, paths in candidates.items():
        selected[key] = None
        for p in paths:
            if _is_vae_source(p):
                selected[key] = str(p)
                break
    return selected


def _set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _write_metadata(args, results_dir, face_loader, art_loader):
    import json
    from datetime import datetime

    metadata = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "proxy_vae_model": args.proxy_vae_model,
        "holdout_model": args.holdout_model,
        "device": args.device,
        "image_size": args.image_size,
        "steps": args.steps,
        "eps": args.eps,
        "seed": args.seed,
        "experiments": args.experiments,
        "face_samples": len(face_loader.dataset) if hasattr(face_loader, "dataset") else None,
        "art_samples": len(art_loader.dataset) if hasattr(art_loader, "dataset") else None,
    }
    (results_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="data")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--eps", type=float, default=8 / 255)
    parser.add_argument("--num-ids", type=int, default=10)
    parser.add_argument("--images-per-id", type=int, default=15)
    parser.add_argument("--num-artists", type=int, default=5)
    parser.add_argument("--images-per-artist", type=int, default=20)
    parser.add_argument("--holdout-model", type=str, default=None)
    parser.add_argument("--proxy-vae-model", type=str, default=None)
    parser.add_argument(
        "--experiments",
        type=str,
        default="exp1,exp2,exp3,exp4",
        help="comma-separated subset: exp1,exp2,exp3,exp4",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    _set_seed(args.seed)
    selected_local = _select_local_models()
    if args.proxy_vae_model is None:
        if selected_local["proxy_default"] is not None:
            args.proxy_vae_model = selected_local["proxy_default"]
        else:
            args.proxy_vae_model = "runwayml/stable-diffusion-v1-5"

    if args.holdout_model is None:
        if selected_local["holdout_default"] is not None:
            args.holdout_model = selected_local["holdout_default"]
        else:
            args.holdout_model = "stabilityai/stable-diffusion-2-1"

    if args.holdout_model == args.proxy_vae_model:
        print("[warn] holdout model equals proxy VAE model; transfer eval may be less informative.")

    data_root = Path(args.data_root)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    face_dataset, face_err = build_imagefolder_subset(
        data_root / "vggface2",
        num_classes=args.num_ids,
        images_per_class=args.images_per_id,
        image_size=args.image_size,
    )
    if face_err:
        print(f"[warn] {face_err}; using dummy data.")
        face_loader = build_dummy_loader(image_size=args.image_size)
    else:
        face_loader = build_loader(face_dataset, batch_size=1)

    art_dataset, art_err = build_imagefolder_subset(
        data_root / "wikiart",
        num_classes=args.num_artists,
        images_per_class=args.images_per_artist,
        image_size=args.image_size,
    )
    if art_err:
        print(f"[warn] {art_err}; using dummy data.")
        art_loader = build_dummy_loader(image_size=args.image_size)
    else:
        art_loader = build_loader(art_dataset, batch_size=1)

    device = args.device
    print(f"Using device: {device}")
    print(f"Proxy VAE model: {args.proxy_vae_model}")
    print(f"Holdout model: {args.holdout_model}")
    enabled = {x.strip() for x in args.experiments.split(",") if x.strip()}
    _write_metadata(args, results_dir, face_loader, art_loader)

    if "exp1" in enabled:
        exp1 = experiment_1_robustness(
            face_loader, device, results_dir, args.steps, args.eps, args.proxy_vae_model
        )
        _write_results(exp1, results_dir / "exp1_results.json")

    if "exp2" in enabled:
        exp2 = experiment_2_transfer(
            face_loader,
            device,
            results_dir,
            args.steps,
            args.eps,
            args.holdout_model,
            args.proxy_vae_model,
        )
        _write_results(exp2, results_dir / "exp2_results.json")

    if "exp3" in enabled:
        exp3 = experiment_3_style(art_loader, device, results_dir, args.steps, args.eps)
        _write_results(exp3, results_dir / "exp3_results.json")

    if "exp4" in enabled:
        exp4 = experiment_4_system_perf(
            device, args.steps, args.eps, args.image_size, results_dir, args.proxy_vae_model
        )
        _write_results(exp4, results_dir / "exp4_results.json")

    print("All experiments completed. Results saved to:", results_dir)


if __name__ == "__main__":
    main()
