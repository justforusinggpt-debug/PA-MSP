#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""SuPreM-SwinUNETR encoder and a symmetric bilateral adrenal classifier.

Target environment: Python 3.8, PyTorch 1.11.x, MONAI 0.9.x.
Only the pretrained Swin encoder is transferred.  The segmentation decoder and
25-class output head are deliberately discarded after strict checkpoint
validation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

import torch
import torch.nn as nn
from monai.networks.nets import SwinUNETR


SUPREM_SWINUNETR_CONFIG: Dict[str, Any] = {
    "img_size": (96, 96, 96),
    "in_channels": 1,
    "pretraining_out_channels": 25,
    "feature_size": 48,
    "spatial_dims": 3,
}


def _extract_checkpoint_state_dict(checkpoint: Any) -> Tuple[Mapping[str, torch.Tensor], str]:
    if isinstance(checkpoint, Mapping):
        for key in (
            "net",
            "state_dict",
            "model_state_dict",
            "network_state_dict",
            "model",
            "network",
        ):
            value = checkpoint.get(key)
            if isinstance(value, Mapping):
                return value, key
        if checkpoint and all(isinstance(key, str) for key in checkpoint.keys()):
            return checkpoint, "root"
    raise ValueError(
        "Unsupported checkpoint. Expected the official SuPreM checkpoint "
        "container (normally checkpoint['net'])."
    )


def _normalize_suprem_key(raw_key: str) -> str:
    """Remove only known leading wrappers; never perform fuzzy suffix matching."""
    key = str(raw_key)
    prefixes = ("module.", "model.", "network.", "backbone.", "features.")
    changed = True
    while changed:
        changed = False
        for prefix in prefixes:
            if key.startswith(prefix):
                key = key[len(prefix) :]
                changed = True
                break
    return key


def _shape_list(tensor: torch.Tensor) -> List[int]:
    return [int(value) for value in tensor.shape]


class SuPreMSwinUNETREncoder(nn.Module):
    """Encoder-only Swin Transformer initialized from SuPreM supervised weights."""

    def __init__(
        self,
        checkpoint_path: str,
        img_size: Tuple[int, int, int] = (96, 96, 96),
        feature_size: int = 48,
        use_checkpoint: bool = False,
        minimum_parameter_coverage: float = 0.999999,
        load_pretrained: bool = True,
    ) -> None:
        super().__init__()
        img_size = tuple(int(value) for value in img_size)
        if len(img_size) != 3 or any(value <= 0 or value % 32 != 0 for value in img_size):
            raise ValueError("Every SwinUNETR input dimension must be positive and divisible by 32")
        if int(feature_size) != 48:
            raise ValueError("The supplied SuPreM checkpoint requires feature_size=48")

        full_model = SwinUNETR(
            img_size=img_size,
            in_channels=1,
            out_channels=int(SUPREM_SWINUNETR_CONFIG["pretraining_out_channels"]),
            feature_size=int(feature_size),
            use_checkpoint=bool(use_checkpoint),
            spatial_dims=3,
        )
        checkpoint_path_obj = Path(checkpoint_path).expanduser().resolve() if checkpoint_path else None
        if load_pretrained:
            if checkpoint_path_obj is None:
                raise ValueError("Training requires the official SuPreM checkpoint")
            report = self._load_strict_encoder(full_model, checkpoint_path_obj, minimum_parameter_coverage)
        else:
            report = {"initialization": "pending_full_trained_state_dict"}

        # Retain exactly one shared encoder; discard all segmentation decoder modules.
        self.swinViT = full_model.swinViT
        self.normalize = bool(full_model.normalize)
        self.output_channels = int(feature_size) * 16
        self.img_size = img_size
        self.checkpoint_path = str(checkpoint_path_obj)
        self.pretrained_report = report

    @staticmethod
    def _load_strict_encoder(
        full_model: nn.Module,
        checkpoint_path: Path,
        minimum_parameter_coverage: float,
    ) -> Dict[str, Any]:
        if not checkpoint_path.is_file():
            raise FileNotFoundError("SuPreM-SwinUNETR checkpoint not found: %s" % checkpoint_path)

        checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
        raw_state, container_key = _extract_checkpoint_state_dict(checkpoint)
        target_state = full_model.state_dict()

        normalized: Dict[str, torch.Tensor] = {}
        duplicate_keys: List[str] = []
        for raw_key, value in raw_state.items():
            if not torch.is_tensor(value):
                continue
            key = _normalize_suprem_key(str(raw_key))
            if key in normalized:
                duplicate_keys.append(key)
            normalized[key] = value
        if duplicate_keys:
            raise RuntimeError("Checkpoint key normalization collision: %s" % duplicate_keys[:10])

        compatible: Dict[str, torch.Tensor] = {}
        shape_mismatches: List[Dict[str, Any]] = []
        for key, tensor in normalized.items():
            if key not in target_state:
                continue
            if tuple(tensor.shape) != tuple(target_state[key].shape):
                shape_mismatches.append(
                    {
                        "key": key,
                        "checkpoint_shape": _shape_list(tensor),
                        "target_shape": _shape_list(target_state[key]),
                    }
                )
                continue
            compatible[key] = tensor

        encoder_state_keys = sorted(key for key in target_state if key.startswith("swinViT."))
        matched_encoder_keys = sorted(key for key in compatible if key.startswith("swinViT."))
        missing_encoder_keys = sorted(set(encoder_state_keys) - set(matched_encoder_keys))
        encoder_shape_mismatches = [
            row for row in shape_mismatches if str(row["key"]).startswith("swinViT.")
        ]

        named_parameters = dict(full_model.named_parameters())
        encoder_parameter_keys = sorted(
            key for key in named_parameters if key.startswith("swinViT.")
        )
        total_parameter_numel = sum(
            int(named_parameters[key].numel()) for key in encoder_parameter_keys
        )
        loaded_parameter_numel = sum(
            int(named_parameters[key].numel())
            for key in encoder_parameter_keys
            if key in compatible
        )
        parameter_coverage = loaded_parameter_numel / max(total_parameter_numel, 1)

        if missing_encoder_keys or encoder_shape_mismatches:
            raise RuntimeError(
                "SuPreM Swin encoder is not an exact tensor match. Missing=%s; shape mismatches=%s"
                % (missing_encoder_keys[:10], encoder_shape_mismatches[:5])
            )
        if parameter_coverage < float(minimum_parameter_coverage):
            raise RuntimeError(
                "SuPreM Swin encoder parameter coverage %.6f is below %.6f"
                % (parameter_coverage, minimum_parameter_coverage)
            )

        load_result = full_model.load_state_dict(compatible, strict=False)
        unexpected_after_load = list(load_result.unexpected_keys)
        if unexpected_after_load:
            raise RuntimeError("Unexpected keys after checkpoint loading: %s" % unexpected_after_load[:10])

        ignored_checkpoint_keys = sorted(set(normalized) - set(target_state))
        report: Dict[str, Any] = {
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_container_key": str(container_key),
            "checkpoint_tensor_count": int(len(normalized)),
            "matched_full_model_tensor_count": int(len(compatible)),
            "target_full_model_tensor_count": int(len(target_state)),
            "swin_encoder_target_tensor_count": int(len(encoder_state_keys)),
            "swin_encoder_matched_tensor_count": int(len(matched_encoder_keys)),
            "swin_encoder_parameter_numel": int(total_parameter_numel),
            "swin_encoder_loaded_parameter_numel": int(loaded_parameter_numel),
            "swin_encoder_parameter_coverage": float(parameter_coverage),
            "missing_full_model_keys": list(load_result.missing_keys),
            "missing_encoder_keys": missing_encoder_keys,
            "shape_mismatches": shape_mismatches,
            "ignored_checkpoint_key_count": int(len(ignored_checkpoint_keys)),
            "ignored_checkpoint_keys_preview": ignored_checkpoint_keys[:20],
        }
        return report

    def forward_levels(self, x: torch.Tensor) -> List[torch.Tensor]:
        levels = self.swinViT(x, self.normalize)
        if not isinstance(levels, (list, tuple)) or len(levels) != 5:
            raise RuntimeError("Expected five Swin feature levels, received %s" % type(levels))
        return list(levels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_levels(x)[-1]


class Stage2Model(nn.Module):
    def __init__(self, config, checkpoint_path=None):
        super().__init__()
        self.config = dict(config)
        strategy = config['encoder_strategy']
        # Reentrant checkpointing is safe when the entire encoder is trainable;
        # keep it off for partial/frozen encoders in torch 1.11.
        self.encoder = SuPreMSwinUNETREncoder(
            checkpoint_path=checkpoint_path, img_size=(96,96,96),
            use_checkpoint=(strategy == 'full'), load_pretrained=checkpoint_path is not None)
        self.pretrained_report = self.encoder.pretrained_report
        self.pooling = config['pooling']
        width = {'deep_avg':768, 'deep_avgmax':1536, 'multiscale':1344}[self.pooling]
        self.projection = nn.Sequential(nn.LayerNorm(width), nn.Linear(width,256), nn.GELU())
        self.classifier = nn.Sequential(nn.Linear(768,256), nn.LayerNorm(256), nn.GELU(),
            nn.Dropout(config['dropout1']), nn.Linear(256,64), nn.GELU(),
            nn.Dropout(config['dropout2']), nn.Linear(64,2))

    def features(self, x):
        levels = self.encoder.forward_levels(x)
        avg = lambda v: v.mean(dim=(2,3,4))
        if self.pooling == 'deep_avg': values = avg(levels[4])
        elif self.pooling == 'deep_avgmax': values = torch.cat([avg(levels[4]),levels[4].flatten(2).max(dim=2).values],dim=1)
        else: values = torch.cat([avg(levels[i]) for i in (2,3,4)],dim=1)
        return self.projection(values)

    def forward(self, left, right):
        if left.ndim != 5 or left.shape != right.shape or tuple(left.shape[1:]) != (1,96,96,96):
            raise ValueError('Expected paired (B,1,96,96,96) volumes')
        n = left.shape[0]
        features = self.features(torch.cat([left,right], dim=0))
        a,b = features[:n],features[n:]
        return self.classifier(torch.cat([(a+b)*.5, torch.abs(a-b), a*b],dim=1))

    def set_encoder_phase(self, epoch, warmup_epochs):
        strategy = self.config['encoder_strategy']
        for p in self.encoder.parameters(): p.requires_grad_(False)
        if strategy == 'frozen' or epoch <= warmup_epochs: return 'frozen'
        if strategy == 'full':
            for p in self.encoder.parameters(): p.requires_grad_(True)
        else:
            names = ('layers4',) if strategy == 'last1' else ('layers3','layers4')
            for name in names:
                for p in getattr(self.encoder.swinViT,name).parameters(): p.requires_grad_(True)
        return strategy

    def parameter_groups(self):
        lr = float(self.config['head_lr'])
        return [dict(params=list(self.encoder.parameters()),lr=lr*self.config['encoder_lr_multiplier'],initial_lr=lr*self.config['encoder_lr_multiplier']),
                dict(params=list(self.projection.parameters())+list(self.classifier.parameters()),lr=lr,initial_lr=lr)]

    def train(self, mode=True):
        super().train(mode)
        checkpoint = bool(mode and self.config['encoder_strategy']=='full' and any(p.requires_grad for p in self.encoder.parameters()))
        for module in self.encoder.modules():
            if hasattr(module,'use_checkpoint'): module.use_checkpoint=checkpoint
        return self
