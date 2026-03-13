import math
from copy import deepcopy

import torch
from tomosipo.Operator import Operator as TomosipoProjector
from tomosipo.torch_support import OperatorFunction, to_autograd


def operator_norm(A, beta, num_iter=10, device='cpu'):
    torch.random.manual_seed(19)
    x = torch.randn(A.domain_shape, device=device)
    for i in range(num_iter):
        x = A.T(beta * beta * A(x))
        x /= torch.norm(x)  # L2 vector-norm

    norm_ATA = (torch.norm(A.T(beta * beta * A(x))) / torch.norm(x)).item()
    return math.sqrt(norm_ATA)


class AutogradedTomosipoOperator(TomosipoProjector):
    def __init__(self, tomosipo_operator, num_extra_dims=0, is_2d=False):
        self.tomosipo_operator = deepcopy(tomosipo_operator)
        self.num_extra_dims = num_extra_dims
        self.is_2d = is_2d

    def __getattr__(self, attr_name):
        if 'tomosipo_operator' not in self.__dict__:
            raise AttributeError(f'tomosipo_operator attribute is not initialized.')
        return getattr(self.tomosipo_operator, attr_name)

    def __call__(self, x):
        return OperatorFunction.apply(x, self.tomosipo_operator, self.num_extra_dims, self.is_2d)

    def transpose(self):
        return AutogradedTomosipoOperator(self.tomosipo_operator.T)



