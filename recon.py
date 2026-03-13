import math

import torch
import torch.nn as nn
import tomosipo as ts
import tqdm

from shared import AutogradedTomosipoOperator


class LowerLevelObjective(nn.Module):
    """Lower-level reconstruction model used by the bilevel optimization loop."""

    def __init__(self, A, y, regularizer):
        super().__init__()
        self.A = A
        self.y = y
        self.regularizer = regularizer
        self.ll_calls = 0

    def update_A_SV(self, beta):
        del beta
        return AutogradedTomosipoOperator(self.A), self.y.clone()

    def __call__(self, **kwargs):
        return self.sirt(**kwargs)

    def sirt(
        self,
        beta,
        lambda_,
        num_iterations,
        min_constraint=None,
        max_constraint=None,
        x_init=None,
        volume_mask=None,
        projection_mask=None,
        progress_bar=False,
        callbacks=(),
    ):
        del callbacks

        device = beta.device
        A, y = self.update_A_SV(beta)

        y_tmp = torch.ones(A.range_shape, device=device)
        C = A.T(beta * y_tmp)
        C[C < ts.epsilon] = math.inf
        C.reciprocal_()

        x_tmp = torch.ones(A.domain_shape, device=device)
        R = beta * A(x_tmp)
        R[R < ts.epsilon] = math.inf
        R.reciprocal_()

        if x_init is None:
            x_cur = torch.zeros(A.domain_shape, device=device)
        else:
            x_cur = x_init.to(device=device).clone()

        if volume_mask is not None:
            x_cur *= volume_mask
            C *= volume_mask

        if projection_mask is not None:
            R *= projection_mask

        for _ in tqdm.trange(num_iterations, disable=not progress_bar):
            y_tmp = beta * A(x_cur)
            y_tmp -= beta * y
            y_tmp *= R
            x_tmp = A.T(beta * y_tmp)
            x_tmp *= C
            x_cur = (1 - lambda_ * C) * x_cur - x_tmp
            if (min_constraint is not None) or (max_constraint is not None):
                x_cur.clamp_(min_constraint, max_constraint)

        self.ll_calls += num_iterations
        return x_cur
