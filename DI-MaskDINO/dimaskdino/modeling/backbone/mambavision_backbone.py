"""
MambaVision-Tiny backbone wrapper for DI-MaskDINO.

Registers MambaVision-Tiny as a Detectron2-compatible Backbone. The returned
feature maps are selected from the experiment config, so the locked F2--F5
model does not accidentally compute or expose res6.

Shape-verified for 256x256 input (PanNuke patch size):
  res2: [B, 80,  64, 64]  stride 4   <- patch_embed output
  res3: [B, 160, 32, 32]  stride 8   <- levels[0] output (downsamples 4->8)
  res4: [B, 320, 16, 16]  stride 16  <- levels[1] output (downsamples 8->16)
  res5: [B, 640,  8,  8]  stride 32  <- levels[2] output (downsamples 16->32)
  res6: [B, 640,  8,  8]  stride 32  <- levels[3] output (stride-32, extra Mamba processing)
"""

import os
import torch
import torch.nn as nn
from pathlib import Path

from detectron2.modeling import BACKBONE_REGISTRY, Backbone, ShapeSpec

from mambavision.models.mamba_vision import MambaVision


@BACKBONE_REGISTRY.register()
class MambaVisionBackbone(Backbone):
    """
    MambaVision-Tiny backbone for DI-MaskDINO / Detectron2.

    Taps the four hierarchical feature levels of MambaVision-Tiny and
    returns them as a dict keyed "res2".."res5" — exactly what DI-MaskDINO's
    pixel decoder (MSDeformAttn encoder) expects.

    Args:
        freeze_backbone (bool): Freeze all backbone parameters. Recommended
            True when GPU memory <= 16 GB to avoid OOM during training.
        pretrained (bool): Download and load ImageNet-1K weights from
            HuggingFace (nvidia/MambaVision-T-1K).  Set False for random init.
        model_path (str): Local cache path for the .pth.tar checkpoint.
            Defaults to /tmp/mambavision_tiny_1k.pth.tar.
        out_features (list[str]): Subset of ["res2","res3","res4","res5"] to
            return.  Must match IN_FEATURES in the pixel-decoder config.
    """

    # Exact channel widths and strides confirmed by shape-verification script.
    # res6 is levels[3] output: same spatial size as res5 but richer Mamba features.
    _CHANNELS = {"res2": 80, "res3": 160, "res4": 320, "res5": 640, "res6": 640}
    _STRIDES  = {"res2":  4, "res3":   8, "res4":  16, "res5":  32, "res6":  32}

    def __init__(
        self,
        freeze_backbone: bool = False,
        pretrained: bool = True,
        model_path: str = "/tmp/mambavision_tiny_1k.pth.tar",
        out_features=None,
    ):
        super().__init__()
        if out_features is None:
            out_features = ["res2", "res3", "res4", "res5"]
        unknown = set(out_features) - set(self._CHANNELS)
        if unknown:
            raise ValueError(f"Unknown MambaVision output features: {sorted(unknown)}")
        self._out_features = list(dict.fromkeys(out_features))

        # ------------------------------------------------------------------
        # Build MambaVision-Tiny with the exact hyperparameters for the T
        # variant (verified against NVlabs/MambaVision mamba_vision_T()).
        # ------------------------------------------------------------------
        self.mambavision = MambaVision(
            dim=80,
            in_dim=32,
            depths=[1, 3, 8, 4],
            window_size=[8, 8, 14, 7],
            mlp_ratio=4,
            num_heads=[2, 4, 8, 16],
            drop_path_rate=0.2,
            in_chans=3,
            num_classes=0,   # disable classification head
        )

        if pretrained:
            self._load_pretrained(model_path)

        if freeze_backbone:
            for param in self.mambavision.parameters():
                param.requires_grad = False
            print("[MambaVisionBackbone] All backbone params frozen — only decoder trains.")
        else:
            print("[MambaVisionBackbone] Full fine-tune mode — all params trainable.")

        print(
            f"[MambaVisionBackbone] Architecture: out_features={self._out_features} "
            f"channels={[self._CHANNELS[f] for f in self._out_features]} "
            f"strides={[self._STRIDES[f] for f in self._out_features]}"
        )

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    def _load_pretrained(self, model_path: str):
        model_path = Path(model_path)
        if not model_path.is_file():
            url = (
                "https://huggingface.co/nvidia/MambaVision-T-1K/resolve/main/"
                "mambavision_tiny_1k.pth.tar"
            )
            print(f"[MambaVisionBackbone] Downloading pretrained weights to {model_path} ...")
            torch.hub.download_url_to_file(url, str(model_path))

        print(f"[MambaVisionBackbone] Loading weights from {model_path}")
        # weights_only=False needed because .pth.tar checkpoint contains argparse.Namespace
        ckpt = torch.load(str(model_path), map_location="cpu", weights_only=False)

        # Checkpoint may be wrapped in {"state_dict": ...} or {"model": ...}
        if isinstance(ckpt, dict):
            state_dict = ckpt.get("state_dict", ckpt.get("model", ckpt))
        else:
            state_dict = ckpt

        # Strip "model." prefix if present
        new_sd = {}
        for k, v in state_dict.items():
            new_sd[k.replace("model.", "", 1)] = v

        missing, unexpected = self.mambavision.load_state_dict(new_sd, strict=False)
        print(
            f"[MambaVisionBackbone] load_state_dict: missing={len(missing)}, "
            f"unexpected={len(unexpected)} (unexpected are usually classifier head in ckpt)"
        )
        if missing:
            print(f"[MambaVisionBackbone] Missing keys: {missing[:8]}{'...' if len(missing) > 8 else ''}")
        if unexpected:
            print(f"[MambaVisionBackbone] Unexpected keys: {unexpected[:8]}{'...' if len(unexpected) > 8 else ''}")
        print("[MambaVisionBackbone] Pretrained weights loaded.")

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (B, 3, H, W) — input image batch.
        Returns:
            dict[str -> Tensor]: feature maps keyed "res2".."res5".
        """
        outputs = {}

        # res2 — patch embedding only, stride 4
        x = self.mambavision.patch_embed(x)
        if "res2" in self._out_features:
            outputs["res2"] = x

        # res3 — after stage 0 (also downsamples from stride-4 to stride-8)
        x = self.mambavision.levels[0](x)
        if "res3" in self._out_features:
            outputs["res3"] = x

        # res4 — after stage 1 (stride 8 -> stride 16)
        x = self.mambavision.levels[1](x)
        if "res4" in self._out_features:
            outputs["res4"] = x

        # res5 — after stage 2 (stride 16 -> stride 32)
        x = self.mambavision.levels[2](x)
        if "res5" in self._out_features:
            outputs["res5"] = x

        # res6 is optional. Do not execute stage 3 for the locked F2--F5 model:
        # it is not consumed there and needlessly increases memory and compute.
        if "res6" in self._out_features:
            x = self.mambavision.levels[3](x)
            outputs["res6"] = x

        return outputs
    # ------------------------------------------------------------------
    # Shape metadata
    # ------------------------------------------------------------------

    def output_shape(self):
        return {
            name: ShapeSpec(
                channels=self._CHANNELS[name],
                stride=self._STRIDES[name],
            )
            for name in self._out_features
        }


@BACKBONE_REGISTRY.register()
def build_mambavision_backbone(cfg, input_shape):
    """
    Config-aware Detectron2 entry point. Experiments that need FREEZE_AT and
    feature routing to be honored must select ``build_mambavision_backbone``;
    registering the module class directly bypasses this translation layer.
    """
    freeze = cfg.MODEL.BACKBONE.FREEZE_AT > 0
    requested_features = list(cfg.MODEL.SEM_SEG_HEAD.IN_FEATURES)
    requested_features.extend(cfg.MODEL.SEM_SEG_HEAD.DEFORMABLE_TRANSFORMER_ENCODER_IN_FEATURES)
    out_features = list(dict.fromkeys(requested_features))
    return MambaVisionBackbone(
        freeze_backbone=freeze,
        pretrained=True,
        out_features=out_features,
    )
