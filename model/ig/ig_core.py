"""Paired-input Integrated Gradients, without a Captum dependency (torch 1.11 compatible)."""
import math
import numpy as np


def gauss_legendre_rule(steps):
    if steps < 2:
        raise ValueError('IG steps must be at least 2')
    nodes, weights = np.polynomial.legendre.leggauss(int(steps))
    return (nodes+1.0)/2.0, weights/2.0


def integrate_paired(score, inputs, baselines, steps=64, progress=None, gradient_method='autograd'):
    """score(left,right) returns one scalar per batch; sum IG covers BOTH inputs."""
    import torch
    if gradient_method not in ('autograd', 'backward'):
        raise ValueError('Unknown gradient method')
    if len(inputs) != 2 or len(baselines) != 2:
        raise ValueError('Expected exactly two aligned inputs/baselines')
    for x, b in zip(inputs, baselines):
        if x.shape != b.shape or x.shape[0] != 1:
            raise ValueError('IG processes one paired patient at a time')
        if not torch.isfinite(x).all() or not torch.isfinite(b).all():
            raise ValueError('Nonfinite input or baseline')
    differences = tuple((x-b).detach() for x, b in zip(inputs, baselines))
    accumulated = tuple(torch.zeros_like(x, dtype=torch.float64) for x in inputs)
    nodes, weights = gauss_legendre_rule(steps)
    with torch.enable_grad():
        for index, (alpha, weight) in enumerate(zip(nodes, weights), 1):
            interpolated = tuple((b+float(alpha)*delta).detach().requires_grad_(True)
                                 for b, delta in zip(baselines, differences))
            value = score(*interpolated)
            if value.numel() != 1 or not torch.isfinite(value).all():
                raise ValueError('Target score must be a finite scalar for this patient')
            if gradient_method == 'backward':
                # Torch 1.11 reentrant checkpointing requires backward(), not autograd.grad().
                # The A510 caller freezes all parameters before enabling this memory mode.
                value.sum().backward()
                gradients = tuple(v.grad for v in interpolated)
                if any(v is None for v in gradients):
                    raise ValueError('An input has no gradient')
            else:
                gradients = torch.autograd.grad(value.sum(), interpolated, create_graph=False,
                                                retain_graph=False, allow_unused=False)
            for total, gradient in zip(accumulated, gradients):
                if not torch.isfinite(gradient).all():
                    raise ValueError('Nonfinite input gradient during IG')
                total.add_(gradient.detach().to(torch.float64), alpha=float(weight))
            if progress and (index == 1 or index % 8 == 0 or index == steps):
                progress(index, int(steps))
    attribution = tuple((delta.to(torch.float64)*total).detach()
                        for delta, total in zip(differences, accumulated))
    with torch.no_grad():
        input_score = float(score(*inputs).item())
        baseline_score = float(score(*baselines).item())
    attribution_sum = sum(float(a.sum().item()) for a in attribution)
    gap = input_score-baseline_score
    delta = attribution_sum-gap
    return attribution, dict(steps=int(steps), input_score=input_score, baseline_score=baseline_score,
        score_difference=gap, attribution_sum=attribution_sum, convergence_delta=delta,
        absolute_convergence_error=abs(delta), relative_convergence_error=abs(delta)/max(abs(gap), 1e-6))


def converged(report, absolute_tolerance, relative_tolerance):
    allowed = absolute_tolerance+relative_tolerance*abs(report['score_difference'])
    return math.isfinite(report['absolute_convergence_error']) and report['absolute_convergence_error'] <= allowed


def constant_roi_baseline(mask, hu=0.0, hu_min=-125.0, hu_max=225.0):
    if not hu_min <= hu <= hu_max:
        raise ValueError('Baseline HU must fall within the original HU clip interval')
    return np.asarray(mask, dtype=np.float32)*np.float32((hu-hu_min)/(hu_max-hu_min))
