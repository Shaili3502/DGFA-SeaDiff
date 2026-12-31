import torch
import torch.nn as nn
import torch.nn.functional as F


class PerceptualLoss(nn.Module):
    """VGG-19 Perceptual Loss (relu1_2, relu2_2, relu3_4, relu4_4).

    Faithful implementation matching SeaDiff and standard vision baselines:
      - Uses official torchvision VGG-19 ImageNet-pretrained weights.
      - All VGG parameters are frozen (requires_grad = False) and eval mode is enforced.
      - Input/target image tensors remain fully differentiable.
      - Lazy loading: VGG-19 is loaded on first forward/feature extraction call so
        lightweight scripts (e.g. dataset validation) do not incur VGG overhead.
      - Strict error handling: if pretrained weights are unavailable, raises a clear
        actionable RuntimeError (silent fallback to random weights is strictly prohibited).
    """

    def __init__(self, device=None, layers=("relu1_2", "relu2_2", "relu3_4", "relu4_4")):
        super().__init__()
        self._target_device = device
        self._vgg = None
        self.requested_layers = set(layers)
        # VGG19 feature indices:
        #  3: relu1_2, 8: relu2_2, 17: relu3_4, 26: relu4_4, 35: relu5_4
        self.layer_name_mapping = {
            "3": "relu1_2",
            "8": "relu2_2",
            "17": "relu3_4",
            "26": "relu4_4",
        }
        # Slice up to layer 27 (covers relu4_4 at index 26)
        self.slice_idx = 27

    def _ensure_initialized(self, target_device=None):
        if self._vgg is not None:
            if target_device is not None:
                dev = torch.device(target_device)
                first_param = next(self._vgg.parameters(), None)
                if first_param is not None and first_param.device != dev:
                    self._vgg.to(dev)
            return

        try:
            from torchvision.models import VGG19_Weights, vgg19

            weights = VGG19_Weights.IMAGENET1K_V1
            vgg_features = vgg19(weights=weights).features[: self.slice_idx]
        except Exception as e:
            raise RuntimeError(
                f"[PerceptualLoss] Pretrained VGG-19 ImageNet weights could not be loaded: {e}. "
                "The SeaDiff baseline and DGFA experiments require official pretrained VGG19 weights. "
                "Silent fallback to random weights is forbidden."
            ) from e

        vgg_features.eval()
        for param in vgg_features.parameters():
            param.requires_grad = False

        dest = target_device or self._target_device
        if dest is not None:
            vgg_features.to(dest)
        self._vgg = vgg_features

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        if len(args) > 0 and (isinstance(args[0], (torch.device, str)) or hasattr(args[0], "type")):
            self._target_device = args[0]
        if self._vgg is not None:
            self._vgg.to(*args, **kwargs)
        return self

    def output_features(self, x: torch.Tensor):
        self._ensure_initialized(target_device=x.device)
        # Standard ImageNet normalization: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        x_norm = (x - mean) / std

        feats = []
        cur = x_norm
        for name, module in self._vgg._modules.items():
            cur = module(cur)
            if name in self.layer_name_mapping:
                layer_name = self.layer_name_mapping[name]
                if layer_name in self.requested_layers:
                    feats.append(cur)
        return feats

    def forward(self, pred_im: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        self._ensure_initialized(target_device=pred_im.device)
        pred_feats = self.output_features(pred_im)
        with torch.no_grad():
            gt_feats = self.output_features(gt)

        losses = []
        for pf, gf in zip(pred_feats, gt_feats):
            losses.append(F.mse_loss(pf, gf))

        if not losses:
            return torch.tensor(0.0, device=pred_im.device, dtype=pred_im.dtype)
        return sum(losses) / len(losses)
