import warnings
import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mim
from math import log10, sqrt
import torch
from simplex import proj_simplex_q
from tomosipo.Operator import Operator as TomosipoProjector
from tomosipo.torch_support import OperatorFunction, to_autograd
from functorch import vjp, jvp
import torch.nn.functional as F
import torch.nn as nn
import math

class OED(nn.Module):
    def __init__(self, beta, theta, x0, lower_level_obj, upper_level_obj, LL_solver, Lg, jacobian, K, M, eta = 1e-4, rho = 5, tau = 0.5, max_iter = 100, nu = 1.05,  save_postfix="", psnr_log =False) -> None:
        super().__init__()
        self.theta = theta
        self.x = x0
        self.K = K
        self.M = M
        self.beta = proj_simplex_q(beta, K, flag_stor=True)
        self.lower_level_obj = lower_level_obj
        self.upper_level_obj = upper_level_obj
        self.LL_jacobian = jacobian
        self.bta_coeff = 1e-2 #1e-5
        self.bta_coeff_lambda = 1e-1 #1e-5
        self.bta_coeff_v = 5e-4
        self.delta = 1
        self.epsilon = 1
        self.LL_iter = 1000# 150
        self.eta = eta
        self.rho = rho
        self.tau = tau
        self.mu = torch.exp(torch.tensor(-3)) #200
        self.l2_regularization = torch.tensor(-np.inf)
        self.max_iter = 500
        self.LL_solver = LL_solver
        self.Lg = Lg
        self.LAinv = 0
        self.LB = 0
        self.lip_cal = None
        self.iter= 0
        self.ll_calls = 0
        self.psnr_log = psnr_log
        self.CG_calls = 0
        self.fixed_step = True
        self.save_postfix = save_postfix
        self.fixed_eps = False
        self.max_ll_reached = False
        self.bt_flag = False
        self.ll_budget = 1e6
        self.max_bt_loop = 1
        self.nu = nu
        self.loss = []
        self.avantage = 0
        self.state = {
            "loss": [],
            "LL_calls": [],
            "eps": [],
            "delta": [],
            "error": [],
            "step_size": [],
            "grads": [],
            "CG_calls": [],
            "params": [],
            "beta": [],            
            "x": None
        
        }
    def call_LL_solver(self, *args, **kwargs):
        # Call the function passed to the class instance
        if self.lower_level_obj.regularizer == "non-smooth":
            return self.lower_level_obj.tv_min3d_solver(*args, **kwargs)
        if self.lower_level_obj.regularizer == "smooth":
            return self.lower_level_obj.nag_ls(*args, **kwargs)
        
    def jacobian(self, *args, **kwargs):
        return self.LL_jacobian(self,*args, **kwargs)
    def jacobiantrans(self, *args, **kwargs):
        return self.LL_jacobiantrans(self,*args, **kwargs)
            
    def grad_upper(self, x_tilda):
        x_tilda.to('cuda').requires_grad_(True)
        out = self.upper_level_obj(x_tilda).to('cuda').to(dtype=torch.float)
        grad = torch.autograd.grad(outputs=out, inputs=x_tilda, grad_outputs=None, create_graph=False, retain_graph=False, only_inputs=True, allow_unused=True)[0]
        x_tilda.to('cuda').requires_grad_(False)
        return grad.detach()

    def hessian(self, A, y, x_rec_,d):
        x_rec_.requires_grad_(True)
        out = self.lower_level_obj(A, y, x_rec_,self.beta, self.theta, self.l2_regularization)
        grad_x = torch.autograd.grad(outputs=out, inputs=x_rec_, grad_outputs=None, create_graph=True, retain_graph=True, only_inputs=True, allow_unused=True)[0] #first get grad using autograd
        hvp = torch.autograd.grad(outputs=grad_x, inputs=x_rec_, grad_outputs=d, create_graph=False, retain_graph=False, only_inputs=True, allow_unused=False)[0]
        x_rec_.requires_grad_(False)
        return hvp.detach()
    

                

    
    def cg(self, b, x_rec_, tol):

        r = b
        p = r
        rsold = (torch.linalg.norm(r)**2).double()
        solution = torch.zeros(x_rec_.shape, device='cuda')
        if torch.linalg.norm(r) <= tol:
            solution = x_rec_.clone().detach()
        k = 0

        A, y = self.lower_level_obj.update_A_SV(self.beta)
        while torch.linalg.norm(r) > tol and k < 500:
            k += 1
            Ap = self.hessian(A, y, x_rec_,p)
            alpha = rsold.double() / torch.dot(p.flatten().double(), Ap.flatten().double())
            solution = solution + alpha * p
            r = r - alpha * Ap
            rsnew = torch.linalg.norm(r)**2
            #print(torch.sqrt(rsnew))
            if torch.sqrt(rsnew) < tol:
                self.lower_level_obj.max_eig = None
                self.lower_level_obj.L = None
                self.CG_calls += k
                return solution
            p = r + (rsnew / rsold) * p
            rsold = rsnew
        self.CG_calls += k
        self.lower_level_obj.max_eig = None
        self.lower_level_obj.L = None    
        return solution.detach()   
         
    def inexact_gradient(self, x, beta, theta, epsilon, delta):
            
        if self.bt_flag:
            x_tilda = self.x
        else:
            x_tilda = self.call_LL_solver(beta, theta[0], theta[1], self.mu * epsilon, self.l2_regularization, self.LL_iter) #self.LL_iter

        v = self.cg(self.grad_upper(x_tilda), x_tilda, self.delta)
        p = self.jacobian(x_tilda, beta, theta, v.float())
        p = tuple(-t for t in p)
        self.x = x_tilda

        return p[0], p[1]


    def backtrack(self, x, beta, theta, p1, p2 , epsilon, bta_coeff, bta_coeff_lambda, bta_coeff_v, rho, tau, max_iter=10):
        for i in range(max_iter):
            p = torch.cat((p1,p2.reshape(1, 2, 1)),dim=1)
            g_old = self.loss[-1]
            beta_new = proj_simplex_q( beta - (bta_coeff * rho**i) *(p1),self.K ,flag_stor=True)
            theta_new0 = theta[0] - (bta_coeff_lambda * rho**i) *(p2[0])
            theta_new1 = theta[1] #- (bta_coeff_v * rho**i) *(p2[1])
            theta_new = torch.tensor([theta_new0, theta_new1],device='cuda')
            x_new = self.call_LL_solver(beta_new, theta_new0, theta_new1, self.mu * epsilon, self.l2_regularization, max_iter = self.LL_iter) #self.LL_iter
            g = self.upper_level_obj(x_new)
            if g + torch.linalg.norm(self.grad_upper(x_new))* epsilon + self.Lg * epsilon**2/2 - g_old + torch.linalg.norm(self.grad_upper(x))* epsilon \
                <= -bta_coeff * rho**i * self.eta*(self.eta) * torch.linalg.norm(p)**2:  #### p1
                self.avantage = 0
                if self.psnr_log:
                    print ('backtrack success', "iter = ", i, "loss = ", g, "psnr = ", psnr(x_new, self.upper_level_obj.x_true))
                else:
                    print ('backtrack success', "iter = ", i, "loss = ", g, "theta = ", theta_new)
                    print(beta_new.view(int(sqrt(self.M)),int(sqrt(self.M))))
                self.state['step_size'].append(bta_coeff * rho**i)
                if not self.fixed_step:
                    self.bta_coeff = bta_coeff * rho**i
                    self.bta_coeff_lambda = bta_coeff_lambda * rho**i
                    self.bta_coeff_v = bta_coeff_v * rho**i

                self.loss.append(g.detach().cpu())
                self.bt_flag = True
                self.state['LL_calls'].append(self.lower_level_obj.ll_calls)
                self.state["CG_calls"].append(self.CG_calls)

                return x_new.detach(), beta_new.detach(), theta_new.detach()
        self.avantage += 1
        print ('backtrack failed',"loss = ", g , "loss_old = ", g_old, "epsilon = ", epsilon, "delta = ", self.delta, "ll = ", self.lower_level_obj.ll_calls,"avantage = ", self.avantage)
        self.bt_flag = False
        self.state['eps'].append(epsilon)
        self.state['delta'].append(self.delta)
        #epsilon *= tau
        if self.fixed_eps:
            self.loss.append(self.loss[-1])
            self.state['LL_calls'].append(self.lower_level_obj.ll_calls)
            self.state["CG_calls"].append(self.CG_calls)
        return x.detach() , beta.detach(), theta.detach()              


    def main(self):
        epsilon = self.epsilon
        self.loss.append(self.upper_level_obj(self.x))
        print("Initial loss = ", self.loss[-1])
        self.state['LL_calls'].append(0)
        self.state["CG_calls"].append(self.CG_calls)
        self.state['eps'].append(epsilon)
        self.state['delta'].append(self.delta)
        x = self.x.clone().detach()


        for i in range(self.max_iter):            
            print("iter = ", i)
            if self.max_ll_reached:
                    break
            if not self.fixed_eps:
                for j in range(self.max_bt_loop):
                    p1, p2 = self.inexact_gradient(self.x.requires_grad_(False), self.beta.requires_grad_(False), self.theta.requires_grad_(False), epsilon, self.delta)
                    self.x, self.beta, self.theta = self.backtrack(self.x, self.beta, self.theta, p1, p2, epsilon, self.bta_coeff, self.bta_coeff_lambda, self.bta_coeff_v, self.rho, self.tau, max_iter= j + 1)
                    if self.bt_flag:
                        epsilon *= self.nu
                        self.bta_coeff *= 10/9
                        self.bta_coeff_lambda *= 10/9
                        self.bta_coeff_v *= 10/9
                        self.delta *= self.nu
                        break
                    if self.max_ll_reached:
                        break
                    epsilon = self.tau *epsilon
                    self.LL_iter = int(self.LL_iter * self.nu)
                    self.delta = self.tau * self.delta
                self.epsilon = epsilon
            else:
                for j in range(self.max_bt_loop):
                    p1, p2 = self.inexact_gradient(self.x, self.beta, self.theta, epsilon, self.delta, self.tau)
                    self.x, self.beta, self.theta = self.backtrack(self.x, self.beta, self.theta, p1, p2, epsilon, self.bta_coeff, self.bta_coeff_lambda, self.bta_coeff_v, self.rho, self.tau, max_iter= j + 10)
                    if self.bt_flag:
                        self.bta_coeff *= 10/9
                        self.bta_coeff_lambda *= 10/9
                        self.bta_coeff_v *= 10/9
                        break
                    if self.max_ll_reached:
                        break
            epsilon = self.epsilon
            self.state['eps'].append(epsilon)
            self.state['delta'].append(self.delta)

            if self.avantage > 20:
                self.state['params'] = self.theta
                self.state['beta'] = self.beta
                self.state['loss'] = self.loss
                self.state['x'] = self.x.detach().cpu()
                torch.save(self.state, f"OED_{self.save_postfix}.pt")
                return             
            if i % 5 == 0 and i > 0:
                self.state['params'] = self.theta
                self.state['beta'] = self.beta
                self.state['loss'] = self.loss
                self.state['x'] = self.x.detach().cpu()
                torch.save(self.state, f"OED_{self.save_postfix}.pt")

        return 
   


    def proj_simplex_q(self, x, q, flag_stor):
        
        x = torch.clip(x, min=0.0, max=1.0)

        def numerical_derivative(f, x, eps=1e-6):
            """
            Numerically approximate the derivative of function f at point x.
            """
            x1 = x + eps
            x2 = x - eps
            return (f(x1) - f(x2)) / (2 * eps)

        def newton_solver(mu_init, x, q, tol=1e-3, max_iter=1000):
            mu = mu_init
            
            f_root = lambda mu: torch.sum(torch.clip(x - mu, 0.0, 1.0)) - q

            for _ in range(max_iter):
                f_val = f_root(mu)
                f_prime = numerical_derivative(f_root, mu)
                
                if f_prime == 0:
                    print("Derivative is zero. No solution found.")
                    return None
                
                mu_next = mu - f_val / f_prime
                
                if torch.abs(mu - mu_next) < tol:
                    return mu_next
                
                mu = mu_next
            
            print("Maximum iterations reached. No solution found.")
            return None

        # Example usage
        mu_init = torch.tensor(0.02, device='cuda')
        mu_final = newton_solver(mu_init, x, q)

        x = torch.clip(x-mu_final, min=0.0, max=1.0)        

        return x




# def make_planar_ct_geometry(phi, theta):

#     #pg = ts.cone_vec(shape = (100,100), src_pos = (source_point[2],source_point[1],source_point[0]), det_pos = (detector_center[2], detector_center[1], detector_center[0]), det_v = (-0.01 *np.cos(phi), 0.01 *np.sin(phi), 0), det_u = (0, 0, 0.01)) 
#     vg = ts.volume(shape=vol_shape, pos=(0,0,0), size=vol_size)
#     pg = ts.cone(angles=np.zeros(1), shape=[100, 100], size=[1, 1], src_det_dist=src_to_det, src_orig_dist=src_to_det)
#     rot_phi = ts.rotate(pos=(0, 0, 0), axis=[0, 0, 1], angles=phi)
#     rot_theta = ts.rotate(pos=0, axis=[0, 1, 0], angles=theta)
#     vg = rot_phi * rot_theta * vg.to_vec()
#     return vg, pg





    
# def ID(beta_p, la, v_s, N):
  
#         x_rec_ = rec.tv_min3d(A_grad, y, beta_p, lam=torch.exp(la), v_smoothing=torch.exp(v_s), tol=epsilon)            
#         w = x_rec_ - x_gt




                       
#         v = cg(op, w, x_rec_, tol=1e-5, l2_reg=0.01)
#         # solver = solve_cg()
#         # v = solver(op, w, ridge=1e-2) #ridge=0.002 also change the smoothing parameter in TV to 1e-16
#         prox_func1 = lambda beta : rec.tv_min3d_modified(A_grad, y, beta, x_rec_, lam = torch.exp(la), v_smoothing=torch.exp(v_s))
#         _, (vjp_beta) = torch.autograd.functional.vjp(prox_func1, beta_p, v)

#         prox_func1 = lambda la_ : rec.tv_min3d_modified(A_grad, y, beta_p, x_rec_, lam = torch.exp(la_), v_smoothing=torch.exp(v_s))
#         _, (vjp_lam) = torch.autograd.functional.vjp(prox_func1, la, v)

#         prox_func1 = lambda v_s_: rec.tv_min3d_modified(A_grad, y, beta_p, x_rec_, lam = torch.exp(la), v_smoothing=torch.exp(v_s_))
#         _, (vjp_v_s) = torch.autograd.functional.vjp(prox_func1, v_s, v)

#         err = torch.linalg.norm(w)**2/torch.linalg.norm(x_gt)**2
#         z = 0.5*torch.linalg.norm(x_rec_ - x_gt)**2 
#         return vjp_beta, vjp_lam, vjp_v_s, z, err


