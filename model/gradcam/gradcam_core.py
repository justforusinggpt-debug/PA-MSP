"""Paired 3D Grad-CAM for the fixed A510 shared Swin encoder.

This module does not load checkpoints, normalize CAMs, or draw figures.  It
returns raw signed maps so an ensemble can average them before the final ReLU.
"""

from contextlib import nullcontext

import torch
import torch.nn.functional as F


def resolve_target_layer(model, layer_name='last_block_norm1'):
    """Return a spatial layer and its tensor layout; never select by heuristics."""
    try:
        if layer_name == 'last_block_norm1':
            return (model.encoder.swinViT.layers4[0].blocks[-1].norm1,
                    'channels_last', 'encoder.swinViT.layers4[0].blocks[-1].norm1')
        if layer_name == 'deep_output':
            return model.encoder.swinViT, 'channels_first', 'encoder.swinViT output[-1]'
    except (AttributeError, IndexError, TypeError) as exc:
        raise ValueError('Model does not expose the expected A510 spatial layer: '+layer_name) from exc
    raise ValueError('Unknown target layer: '+str(layer_name))


def _score(logits, target):
    if target == 'UPA_minus_BPA':
        return logits[0, 1]-logits[0, 0]
    if str(target).lower() == 'upa':
        return logits[0, 1]
    if str(target).lower() == 'bpa':
        return logits[0, 0]
    raise ValueError('Unknown Grad-CAM score target: '+str(target))


def _channels_first(tensor, layout):
    if layout == 'channels_last':
        return tensor.permute(0, 4, 1, 2, 3).contiguous()
    return tensor


def paired_gradcam(model, left, right, target='UPA_minus_BPA', layer_name='last_block_norm1'):
    """Compute one bilateral raw Grad-CAM from the same patient-level output.

    Inputs are FP32 tensors shaped ``(1,1,D,H,W)``. A510 concatenates left then
    right on the batch dimension and invokes its shared encoder once. Returned
    CAM tensors use that same ordering: element zero is left, one is right.

    The hook makes the selected activation a gradient leaf when necessary.
    Earlier frozen encoder layers therefore need no gradient graph, while the
    partial derivative of the unchanged downstream score is preserved. All
    parameters stay frozen for this calculation, and input/model/checkpointing
    flags and hooks are restored in ``finally``. No weight values are edited.
    """
    if (left.ndim != 5 or left.shape != right.shape or left.shape[0] != 1 or
            left.shape[1] != 1 or any(v < 1 for v in left.shape[2:])):
        raise ValueError('Expected paired (1,1,D,H,W) input tensors')
    if left.dtype != torch.float32 or right.dtype != torch.float32:
        raise ValueError('Grad-CAM requires FP32 inputs')
    if left.device != right.device:
        raise ValueError('Left and right must share a device')
    if not torch.isfinite(left).all() or not torch.isfinite(right).all():
        raise ValueError('Nonfinite Grad-CAM input')
    # Validate score selection before mutating any model execution flags.
    _score(torch.zeros((1, 2)), target)
    selected, layout, layer_path = resolve_target_layer(model, layer_name)
    was_training = model.training
    training_flags = [(module, module.training) for module in model.modules()]
    flags = [(parameter, parameter.requires_grad) for parameter in model.parameters()]
    checkpoints = [(module, module.use_checkpoint) for module in model.modules()
                   if hasattr(module, 'use_checkpoint')]
    captured = []
    hook = None

    def capture(module, arguments, output):
        activation = output[-1] if layer_name == 'deep_output' else output
        if not isinstance(activation, torch.Tensor) or activation.ndim != 5:
            raise ValueError('Target layer must expose one spatial 5D tensor')
        if activation.shape[0] != 2:
            raise ValueError('Shared encoder target must contain left/right as batch elements 0/1')
        if captured:
            raise ValueError('Target layer was called more than once; expected the original batched bilateral forward')
        if not torch.isfinite(activation).all():
            raise ValueError('Nonfinite target-layer activation')
        if not activation.requires_grad:
            activation.requires_grad_(True)
        captured.append(activation)

    try:
        model.eval()
        for parameter, _ in flags:
            parameter.requires_grad_(False)
        for module, _ in checkpoints:
            module.use_checkpoint = False
        hook = selected.register_forward_hook(capture)
        # Explicit enable_grad also works if the caller is inside no_grad().
        amp = torch.cuda.amp.autocast(enabled=False) if left.is_cuda else nullcontext()
        with torch.enable_grad(), amp:
            logits = model(left.detach(), right.detach())
            if logits.shape != (1, 2) or not torch.isfinite(logits).all():
                raise ValueError('A510 must return finite logits shaped (1,2)')
            if len(captured) != 1:
                raise ValueError('Selected spatial layer was not reached by the forward pass')
            score = _score(logits, target)
            if not score.requires_grad:
                raise ValueError('Selected layer has no differentiable path to the chosen score')
            gradient, = torch.autograd.grad(score, captured[0], allow_unused=True,
                                            retain_graph=False, create_graph=False)
            if gradient is None:
                raise ValueError('Selected layer is disconnected from the chosen score')
            if not torch.isfinite(gradient).all():
                raise ValueError('Nonfinite target-layer gradient')
            activation_cf = _channels_first(captured[0].detach(), layout)
            gradient_cf = _channels_first(gradient.detach(), layout)
            weights = gradient_cf.mean(dim=(2, 3, 4), keepdim=True)
            signed = (weights*activation_cf).sum(dim=1, keepdim=True)
            positive = F.relu(signed)
            upsampled = F.interpolate(positive, size=left.shape[2:],
                                     mode='trilinear', align_corners=False)
            if not torch.isfinite(signed).all() or not torch.isfinite(upsampled).all():
                raise ValueError('Nonfinite Grad-CAM output')
            report = dict(target=target, layer_name=layer_name, layer_path=layer_path,
                tensor_layout_at_target=layout, activation_shape=list(captured[0].shape),
                native_spatial_shape=list(signed.shape[2:]), input_spatial_shape=list(left.shape[2:]),
                native_resolution_note='Coarse feature-grid response; interpolation does not create voxel-level localization precision.',
                gradient_method='torch.autograd.grad(score, captured_layer_activation)',
                upstream_gradient_graph_required=False, checkpointing_disabled_for_CAM=True,
                side_order=['left', 'right'], normalization_applied=False,
                relu_applied_after_channel_sum=True, score_value=float(score.detach().cpu()),
                gradient_l1_by_side=[float(g.abs().sum().cpu()) for g in gradient_cf],
                signed_native_min_by_side=[float(v.min().cpu()) for v in signed],
                signed_native_max_by_side=[float(v.max().cpu()) for v in signed],
                positive_native_sum_by_side=[float(v.sum().cpu()) for v in positive])
            return dict(logits=logits.detach().float().cpu(),
                signed_cam_native=signed.detach().float().cpu(),
                positive_cam_native=positive.detach().float().cpu(),
                positive_cam_input=upsampled.detach().float().cpu(), report=report)
    finally:
        if hook is not None:
            hook.remove()
        for parameter, value in flags:
            parameter.requires_grad_(value)
        model.train(was_training)
        for module, value in training_flags:
            module.training = value
        for module, value in checkpoints:
            module.use_checkpoint = value

