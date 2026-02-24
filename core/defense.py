import torch
import torch.nn.functional as F

from core.diff_aug import AugmentationPool


class AntiInterferenceDefense:
    def __init__(self, proxy_models, device="cuda"):
        self.proxy_models = proxy_models
        self.device = device
        self.aug_pool = AugmentationPool().to(device)

    def _normalize_grad(self, grad, eps=1e-12):
        norm = grad.flatten(1).norm(p=2, dim=1).view(-1, 1, 1, 1)
        return grad / (norm + eps)

    def _aggregate_model_grads(self, grads):
        # Patent-style aggregation: normalize each proxy gradient, then average.
        normalized = [self._normalize_grad(g) for g in grads]
        return torch.stack(normalized, dim=0).mean(dim=0)

    def generate_perturbation(
        self,
        image,
        target_features=None,
        eps=8 / 255,
        steps=50,
        step_size=None,
        use_cosine_grad_strategy=True,
    ):
        """
        image: [B, 3, H, W] in [0, 1]
        target_features: dict(model -> target tensor) for targeted mode; None for untargeted.
        """
        image = image.to(self.device)
        if step_size is None:
            step_size = eps / max(steps, 1)

        # Random start inside L_inf ball improves robustness and matches PGD-style updates.
        delta = torch.empty_like(image, device=self.device).uniform_(-eps, eps)
        delta = torch.clamp(image + delta, 0, 1) - image
        delta.requires_grad_(True)

        cached_orig_features = {}
        if target_features is None:
            with torch.no_grad():
                for model in self.proxy_models:
                    cached_orig_features[model] = model(image).detach()

        for _ in range(steps):
            adv_image = torch.clamp(image + delta, 0, 1)
            transformed_image = self.aug_pool(adv_image)

            model_grads = []
            for model in self.proxy_models:
                features = model(transformed_image)
                if target_features is None:
                    orig_features = cached_orig_features[model]
                    loss = F.cosine_similarity(
                        features.flatten(1), orig_features.flatten(1)
                    ).mean()
                else:
                    loss = F.mse_loss(features, target_features[model])

                grad = torch.autograd.grad(
                    loss,
                    delta,
                    retain_graph=True,
                    create_graph=False,
                    allow_unused=False,
                )[0]
                model_grads.append(grad.detach())

            if use_cosine_grad_strategy and len(model_grads) > 1:
                agg_grad = self._aggregate_model_grads(model_grads)
            else:
                agg_grad = torch.stack(model_grads, dim=0).mean(dim=0)

            with torch.no_grad():
                delta.add_(step_size * agg_grad.sign())
                delta.clamp_(-eps, eps)
                delta.copy_(torch.clamp(image + delta, 0, 1) - image)

            delta = delta.detach().requires_grad_(True)

        return (image + delta).detach()
