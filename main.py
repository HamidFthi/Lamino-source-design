import torch
from ts_algorithms.callbacks import call_all_callbacks
from tomosipo.Operator import Operator as TomosipoProjector
from copy import deepcopy
import math
import tomosipo as ts
import tqdm
import numpy as np
import matplotlib.pyplot as plt
torch.random.manual_seed(19)
np.random.seed(19)
from main_Chamboll import *


def operator_norm(A, beta, num_iter=10, device='cpu'):
    torch.random.manual_seed(19)
    x = torch.randn(A.domain_shape, device=device)
    for i in range(num_iter):
        x = A.T(beta * beta *A(x))
        x /= torch.norm(x)  # L2 vector-norm

    norm_ATA = (torch.norm(A.T(beta * beta *A(x))) / torch.norm(x)).item()
    return math.sqrt(norm_ATA)



def magnitude(z,v=0):
    return torch.sqrt(z[0:1,:] ** 2 + z[1:2,:] ** 2 + z[2:3,:] ** 2 + v**2)


def clip(z, lamb, v):
    return z * torch.clamp(torch.exp(lamb) / (magnitude(z,torch.exp(v))), min=None, max=1.0)



def grad_3D(x):
    weight = x.new_zeros(3, 1, 3, 3, 3)
    weight[0, 0] = torch.tensor([
        [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
        [[0, -1, 0], [0, 1, 0], [0, 0, 0]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
        ])
    weight[1, 0] = torch.tensor([
        [[0, 0, 0], [0, -1, 0], [0, 0, 0]],
        [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
        ])
    weight[2, 0] = torch.tensor([
        [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
        [[0, 0, 0], [-1, 1, 0], [0, 0, 0]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
        ])
    weight = weight.to(x.device)

    x = x.unsqueeze(0) # Add channel dimension
    out = torch.conv3d(x, weight, padding=1)
    return out[:, :, :, :]


def grad_3D_T(y):
    weight = y.new_zeros(3, 1, 3, 3, 3)
    weight[0, 0] = torch.tensor([
        [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
        [[0, -1, 0], [0, 1, 0], [0, 0, 0]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
        ])
    weight[1, 0] = torch.tensor([
        [[0, 0, 0], [0, -1, 0], [0, 0, 0]],
        [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
        ])
    weight[2, 0] = torch.tensor([
        [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
        [[0, 0, 0], [-1, 1, 0], [0, 0, 0]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
        ])
    weight = weight.to(y.device)
    out = torch.conv_transpose3d(y, weight, padding=1)
    return out[0, ...]      # Remove channel dimension



def ATA_max_eigenvalue(A, beta, num_iterations=10, stop_ratio=1, volume_mask=None, projection_mask=None):

    x = torch.ones(A.domain_shape, dtype=torch.float32, device='cuda')
    if volume_mask is not None:
            x *= volume_mask
    x_next = torch.zeros(A.domain_shape, dtype=torch.float32)
    y_tmp = torch.zeros(A.range_shape, dtype=torch.float32)
    
    for i in range(num_iterations):
        y_tmp = A(x)
        if projection_mask is not None:
            y_tmp *= projection_mask
        x_next = A.T(beta * beta * y_tmp)
        if volume_mask is not None:
            x_next *= volume_mask
        
        ratio = x_next/x
        lower_bound = torch.min(torch.nan_to_num(ratio, nan=float("inf")))
        upper_bound = torch.max(torch.nan_to_num(ratio, nan=float("-inf")))
        x = x_next.clone()
        x = x / ((upper_bound + lower_bound) / 2)  # Out-of-place normalization
        if upper_bound/lower_bound <= stop_ratio:
            break
    
    return lower_bound, upper_bound



def operator_norm_plus_grad3D(A, beta, num_iter=50, device='cpu'):
    x = torch.randn(size=(A.domain_shape), device=device)
    operator_norm_estimate = 0.0
    #print("Estimating 3D operator norm...")
    for i in range(num_iter):
        y_A =  A(x)
        y_TV = grad_3D(x)
        grad_T_y_TV = grad_3D_T(y_TV)
        x_new = A.T(beta * beta *y_A) + grad_3D_T(y_TV)
        operator_norm_estimate = torch.norm(x_new) / torch.norm(x)
        x = x_new / torch.norm(x_new)

    norm_ATA = operator_norm_estimate.item()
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
    


class LowerLevelObjective(nn.Module):
    def __init__(self, A, y, regularizer):
        super(LowerLevelObjective, self).__init__()
        self.A = A
        self.y = y
        self.index = None
        self.regularizer = regularizer
        self.max_eig = None
        self.L = None
        self.ll_calls = 0


    def update_A_SV(self, beta):
        A = self.A
        y = self.y.clone()
        scale = operator_norm(A, beta, device='cuda')
        S = ts.scale(1 / scale, pos=A.volume_geometry.pos)
        A = ts.operator(S * A.volume_geometry, S * A.projection_geometry.to_vec())
        A = AutogradedTomosipoOperator(A)  # TODO: Make tomo functions independent from operators
        y /= scale
        return A, y




    def TV3D(self,x, nu):
        return torch.sum(magnitude(grad_3D(x),nu))

    def forward(self, A_, y_, x, beta, theta, l2_reg):

        return (0.5*torch.linalg.norm(beta * (A_(x)-y_))**2 + torch.exp(theta[0]) * self.TV3D(x, torch.exp(theta[1])) + 0.5*torch.exp(l2_reg)*torch.norm(x)**2)#/ (x.shape[0]*x.shape[1]*x.shape[2])

    def tv_min3d_solver(self, beta, lam, v_smoothing, tol, l2, max_iter=2000, L=None, non_negativity=False):
        

        # beta = torch.ones_like(beta, device='cuda')
        def obj_fun(A_, y_, x, beta, theta, l2_reg):
            return (0.5*torch.linalg.norm(beta * (A_(x)-y_))**2 + torch.exp(theta[0]) * self.TV3D(x, torch.exp(theta[1]))
                     + 0.5*torch.exp(l2_reg)*torch.norm(x)**2)#/ (x.shape[0]*x.shape[1]*x.shape[2])

        A, y = self.update_A_SV(beta)
        if L is None:
            L = operator_norm_plus_grad3D(A, beta, num_iter=30, device='cuda')
        t = 1.0 / L
        s = 1.0 / L
        theta_coeff = 1        
        u = torch.zeros(size=(A.domain_shape), device='cuda')
        p = torch.zeros(A.range_shape, device='cuda')
        q = grad_3D(u)                  # contains zeros (and has correct shape)
        u_avg = torch.clone(u)
        for n in range(max_iter):
            p = (p + s * (beta *(A(u_avg) - y))) / (1 + s)
            q = clip(q + s * grad_3D(u_avg), lam, torch.tensor(-math.inf))

            # Incorporate the L2 regularization in the primal update step
            u_new = u - (t * A.T(beta *  p) + t * grad_3D_T(q)+ t*torch.exp(l2)*u_avg) 

            if non_negativity:
                u_new = torch.clamp(u_new, min=0.0, max=None)
            u_avg = u_new + theta_coeff * (u_new - u)
            u = u_new

            #if not derivative_cal:            
            Grad = torch.autograd.grad(outputs=obj_fun(A, y, u.requires_grad_(True), beta, torch.tensor([lam, v_smoothing]), l2), inputs=u, grad_outputs=None, create_graph=False, retain_graph=False, only_inputs=True, allow_unused=True)[0].detach()
            u.requires_grad_(False)
            # print(torch.linalg.norm(Grad), end=" ")
            # if (torch.linalg.norm(Grad)) < tol:
            #     self.ll_calls += n
            #     return u.squeeze(1).detach()

        self.ll_calls += n
        return u.squeeze(1).detach()
    

    def nag_ls(self, beta, lam, v_smoothing, tol, max_iter = 2000, max_eigen=None, min_eigen=0, min_constraint=None, max_constraint=None, x_init=None,
    volume_mask=None, projection_mask=None, progress_bar=False, callbacks=()):

        A = self.A
        y = self.y
    # Calculate the maximum eigenvalue of A.T*A if it wasn't provided and show
    # a warning when this takes more than 10 seconds
        if max_eigen is None:
            warning_timeout = 10
            start_time = time.time()
            _, max_eigen = ATA_max_eigenvalue(A, beta, num_iterations=50, stop_ratio=1.01)
            calculation_time = time.time() - start_time
            
            if calculation_time >= warning_timeout:
                warnings.warn(
                "The max_eigen parameter was not set when calling the nag_ls"
                " function, so it had to be calculated, which took"
                f" {calculation_time:.1f} seconds. Calculate the maximum"
                " eigenvalue once for your geometry with"
                " ts_algorithms.ATA_max_eigenvalue and then store it to skip this"
                " step when using nag_ls on the same geometry multiple times. \n"
                f" The calulated max_eigen parameter was {max_eigen}"
            )
        
        L = 2*(max_eigen + torch.exp(lam))   # Lipschitz constant of the gradient

        # Allocate memory on the right device for all used vectors
        dev = y.device
        y_tmp = torch.zeros(A.range_shape, device=dev, dtype=torch.float32)
        if x_init is None:
            x_cur = torch.zeros(A.domain_shape, device=dev, dtype=torch.float32)
        else:
            with torch.cuda.device_of(y):
                x_cur = x_init.clone()
        x_prev = x_cur.clone()
        z = torch.zeros(A.domain_shape, device=dev, dtype=torch.float32)
        z_half_grad = torch.zeros(A.domain_shape, device=dev, dtype=torch.float32)


        # Initialize the variables related to the step size 
        step_lambda = 0
        next_step_lambda = (1 + math.sqrt(1 + 4 * step_lambda * step_lambda)) / 2



        # Main loop of the algorithm
        # tqdm is used to show a progress bar
        for iteration in tqdm.trange(max_iter, disable=not progress_bar):
            # take a step in the direction of the gradient
            y_tmp = A(z)
            y_tmp -= y
            if projection_mask is not None:
                y_tmp *= projection_mask
            z_half_grad = A.T(beta * beta * y_tmp)
            z_half_grad += torch.exp(lam) * z
            if volume_mask is not None:
                z_half_grad *= volume_mask
            
            x_cur, x_prev = x_prev, x_cur

            x_cur[...] = z - (2/L) * z_half_grad
            if (min_constraint is not None) or (max_constraint is not None):
                x_cur.clamp_(min_constraint, max_constraint)
            
            # Apply momentum
            step_lambda = next_step_lambda
            next_step_lambda = (1 + math.sqrt(1 + 4 * step_lambda * step_lambda)) / 2
            step_gamma = (1 - step_lambda) / next_step_lambda
            z[...] = ((1 - step_gamma) * x_cur) + (step_gamma * x_prev)
                
            # Call all callbacks and stop iterating if one of the callbacks
            # indicates to stop
            if call_all_callbacks(callbacks, x_cur, iteration):
                break

            print("Grad = ", torch.norm(z_half_grad))            
            if(torch.norm(z_half_grad) < tol):
                return x_cur
            
        return x_cur
    def nag_ls_fixed(self, x, beta, la, v=0, max_eigen=None):

        A = self.A
        y = self.y
        if self.max_eig is None:
            warning_timeout = 10
            start_time = time.time()
            _, max_eigen = ATA_max_eigenvalue(A, beta, num_iterations=50, stop_ratio=1.01)
            calculation_time = time.time() - start_time
            
            if calculation_time >= warning_timeout:
                warnings.warn(
                "The max_eigen parameter was not set when calling the nag_ls"
                " function, so it had to be calculated, which took"
                f" {calculation_time:.1f} seconds. Calculate the maximum"
                " eigenvalue once for your geometry with"
                " ts_algorithms.ATA_max_eigenvalue and then store it to skip this"
                " step when using nag_ls on the same geometry multiple times. \n"
                f" The calulated max_eigen parameter was {max_eigen}"
            )
            self.max_eig = max_eigen

        L = 2*(self.max_eig + torch.exp(la))   # Lipschitz constant of the gradient

        # Allocate memory on the right device for all used vectors
        dev = y.device
        y_tmp = torch.zeros(A.range_shape, device=dev, dtype=torch.float32)



        y_tmp = A(x)
        y_tmp -= y

        z_half_grad = A.T(beta * beta * y_tmp)
        z_half_grad += torch.exp(la) * x


        return (x - (2/L) * z_half_grad)
        

                

class UpperLevelObjective(nn.Module):
    def __init__(self, lower_level_obj, x_true):
        super(UpperLevelObjective, self).__init__()
        self.x_true = x_true.float()

    def forward(self, x):
        return (0.5 * torch.linalg.norm(x-self.x_true)**2)#/(x_gt.shape[0]*x_gt.shape[1]*x_gt.shape[2])




def jacobian(self, x, beta, theta, d):

    A, y = self.lower_level_obj.update_A_SV(self.beta)

    x.requires_grad_(True)
    beta.requires_grad_(True)
    theta.requires_grad_(True)
    out = self.lower_level_obj(A, y, x, beta, theta, self.l2_regularization)
    grad_x = torch.autograd.grad(outputs=out, inputs=x, grad_outputs=None, create_graph=True, retain_graph=True, only_inputs=True, allow_unused=True)[0] #first get grad using autograd
    gradvp = torch.dot(grad_x.flatten(),d.flatten())
    jvp_beta = torch.autograd.grad(outputs=gradvp, inputs=beta, grad_outputs=torch.ones(gradvp.shape).requires_grad_(True), create_graph=True, retain_graph=True, only_inputs=True, allow_unused=True)[0]
    jvp_theta = torch.autograd.grad(outputs=gradvp, inputs=theta, grad_outputs=torch.ones(gradvp.shape).requires_grad_(True), create_graph=True, retain_graph=True, only_inputs=True, allow_unused=True)[0]
    x.requires_grad_(False)
    beta.requires_grad_(False)
    theta.requires_grad_(False)

    return jvp_beta.detach(), jvp_theta.detach()


def FISTA(self,theta, x, tol, max_iter):
    t = 0
    tau = 0
    for k in range(max_iter):
        x_old = x
        self.mu = (1)
        mu = self.mu
        L = (1+ (torch.exp(theta[0])/torch.exp(theta[1]))* torch.sqrt(torch.tensor(8)))
        tau = 1/L
        q = tau*mu
        t_old = t
        t = (1-q*t**2+torch.sqrt((1-q*t**2)**2+4*t**2))/2
        beta = ((t_old-1)*(1-t*q))/(t*(1-q))
        z = (x + beta * (x-x_old))
        p = torch.autograd.grad(outputs=self.lower_level_obj(z,theta), inputs=z, grad_outputs=None, create_graph=False, retain_graph=False, only_inputs=True, allow_unused=True)[0].detach()
        if (torch.linalg.norm(p)/mu) < tol:
            x = z -  tau*p
            self.ll_calls += k
            return x.detach()
        x = z -  tau*p
    self.ll_calls += k
    return x.detach()

def Image_import(im_width, im_depth, im_height, type, path, transpose):

    file_path = path
    a = np.fromfile(file_path, dtype=type)
    vol = np.reshape(a, (im_width, im_depth, im_height))
    if transpose:
        vol = vol.transpose(1,0,2)

    return vol

def create_2d_square_phantom(size=100):
    """
    Create a 2D square phantom with specified size.
    Returns a square phantom with a centered square of higher intensity.
    """
    phantom = np.zeros((1,size, size), dtype=np.float32)
    
    # Create a centered square with 1/4 the size on each dimension
    center = size // 2
    quarter_size = size // 4
    
    start_idx = center - quarter_size
    end_idx = center + quarter_size
    
    # Fill the centered square with intensity 1.0
    phantom[0, start_idx:end_idx, start_idx:end_idx] = 1.0
    
    return phantom

def cat_list_to_tensor(list_tx):
    return torch.cat([xx.view([-1]) for xx in list_tx])

def make_geometries(M, num_pixels):
    pixle_size = 0.01
    object_shape = [1, num_pixels, num_pixels]

    pg = ts.cone(angles=1, shape=[1, 2*num_pixels], size=[pixle_size, 2*num_pixels*pixle_size], src_det_dist=2, src_orig_dist=2)
    vg = ts.volume(shape=object_shape, pos=[0, 0, 0], size=[pixle_size, num_pixels*pixle_size, num_pixels*pixle_size])
    rot_phi = ts.rotate(pos= [0,0, 0], axis=[1, 0, 0], angles=np.linspace(0, 2*np.pi, M))
    vg = rot_phi * vg
    A = ts.operator(vg, pg)

    return A


# Create 2D square phantom
x_gt = torch.from_numpy(create_2d_square_phantom(size=100)).to('cuda')
M = 36
num_pixels = 100
A = make_geometries(M, num_pixels)

y = A(x_gt)
beta = torch.ones([1,M,1]).to('cuda')


lower_level_obj = LowerLevelObjective(A, y.to('cuda'), "non-smooth")
upper_level_obj = UpperLevelObjective(lower_level_obj, x_gt.to('cuda'))

theta = torch.tensor([-7.0, -10.0])
Lg = 1
x = torch.zeros(A.domain_shape).float()
x = x.to('cuda')
lower_level_obj.to('cuda')
upper_level_obj.to('cuda')
theta = theta.to('cuda')



for index, postfix in enumerate( ["set3"]):
    if index == 0:
        K=4
        model = OED(beta, theta, x, lower_level_obj, upper_level_obj, lower_level_obj.tv_min3d_solver, Lg, jacobian, K, M, save_postfix = postfix)

    model.main()
