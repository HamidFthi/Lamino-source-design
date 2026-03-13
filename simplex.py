import torch


def proj_simplex_q(x, q, flag_stor=True, tol=1e-6, max_iter=100):
    """
    Project `x` onto the capped simplex {z | 0 <= z <= 1, sum(z) = q}.

    The implementation uses bisection on the scalar shift parameter of
    the clipped projection.
    """
    del flag_stor  # kept for backward compatibility with the existing call sites

    target = torch.as_tensor(q, device=x.device, dtype=x.dtype)
    flat = x.reshape(-1)

    if flat.numel() == 0:
        return x.clone()

    target = target.clamp_(0, flat.numel())
    lower = (flat - 1.0).min()
    upper = flat.max()

    for _ in range(max_iter):
        midpoint = 0.5 * (lower + upper)
        projected_sum = torch.clamp(flat - midpoint, min=0.0, max=1.0).sum()
        if torch.abs(projected_sum - target) <= tol:
            lower = upper = midpoint
            break
        if projected_sum > target:
            lower = midpoint
        else:
            upper = midpoint

    projected = torch.clamp(flat - upper, min=0.0, max=1.0)
    return projected.view_as(x)
