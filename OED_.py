import numpy as np
import matplotlib.pyplot as plt
import torch
from simplex import proj_simplex_q
from scipy.sparse.linalg import lsqr as sp_lsqr, LinearOperator
import torch.nn as nn
from pathlib import Path
from display_angles import plot_beta_circle
from tqdm import trange
class OED(nn.Module):
    def __init__(self, beta, lower_level_obj, upper_level_obj, K, M, save_postfix="") -> None:
        super().__init__()
        self.lambda_ = 0.01
        self.K = K
        self.M = M
        self.beta = proj_simplex_q(beta, K, flag_stor=True)
        self.lower_level_obj = lower_level_obj
        self.upper_level_obj = upper_level_obj
        self.bta_coeff = 1e-5 #1e-5
        self.LL_iter = 50# 150
        self.max_iter = 1000
        self.save_postfix = save_postfix
        self.loss = []
        self._prepare_output_dirs()

    def _prepare_output_dirs(self):
        self.output_root = Path("direct-beta")
        if self.save_postfix:
            self.output_root = self.output_root / self.save_postfix

        self.train_output_dir = self.output_root / "train"
        self.train_recon_dir = self.train_output_dir / "reconstructions"
        self.train_design_dir = self.train_output_dir / "designs"
        self.validation_output_dir = self.output_root / "validation"
        self.validation_design_dir = self.validation_output_dir / "designs"
        self.validation_recon_dir = self.validation_output_dir / "reconstructions"

        for directory in (
            self.output_root,
            self.train_output_dir,
            self.train_recon_dir,
            self.train_design_dir,
            self.validation_output_dir,
            self.validation_design_dir,
            self.validation_recon_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


    def _plot_training_history(self):
        if not self.loss_hist and not self.loss:
            return

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        axes[0].plot(self.loss_hist)
        axes[0].set_title("Training Loss")
        axes[0].set_xlabel("Step")
        axes[0].set_ylabel("Loss")
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(self.loss)
        axes[1].set_title("Reconstruction MSE")
        axes[1].set_xlabel("Step")
        axes[1].set_ylabel("MSE")
        axes[1].grid(True, alpha=0.3)

        fig.tight_layout()
        plot_name = self.train_output_dir / "training_history.png"
        fig.savefig(plot_name, dpi=200)
        plt.close(fig)


    def jacobian(self, x, beta):
        A, y = self.lower_level_obj.update_A_SV(self.beta)
        x_residual = x - self.upper_level_obj.x_true
        # small Tikhonov damping to stabilize the inverse
        x_ = lsqr_solve(A, beta, x_residual, max_iter=10000, tol=1e-20, x0=None, damp=self.lambda_)     
        
        C = torch.zeros(*y.shape, beta.shape[1], device=y.device, dtype=y.dtype)
        y_residual = y - A(x) 
        for i in range(beta.shape[1]):
            C[:, :, :, i] = y_residual[:, i, :].unsqueeze(1)

        grad = torch.tensordot(C, x_, dims=([0,1,2],[0,1,2]))

        return grad.unsqueeze(0).unsqueeze(2)

    
    def _save_design_plot(self, beta_tensor, save_path, title):
        beta_flat = beta_tensor.detach().view(-1)
        if beta_flat.numel() == 0:
            return
        n_large = max(1, min(self.K, beta_flat.numel()))
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plot_beta_circle(
            beta_flat.view(1, -1, 1),
            save_path=str(save_path),
            title=title,
            n_large=n_large,
        )

    @staticmethod
    def _select_snapshot_slice(tensor):
        if tensor.ndim >= 3:
            return tensor[tensor.shape[0] // 5]
        return tensor
    
    def _save_training_snapshot(self, iteration, output_tensor, target_tensor, beta_tensor):
        recon_path = self.train_recon_dir / f"iter_{iteration:06d}.png"
        output_slice = self._select_snapshot_slice(output_tensor)
        target_slice = self._select_snapshot_slice(target_tensor)
        self._save_reconstruction_plot(
            output_slice,
            target_slice,
            recon_path,
            title=f"Training reconstruction @ iter {iteration}",
        )
        if beta_tensor is not None:
            design_path = self.train_design_dir / f"iter_{iteration:06d}.png"
            self._save_design_plot(beta_tensor, design_path, f"Design @ iter {iteration}")

    @staticmethod
    def _to_2d_image(tensor):
        image = tensor.detach().cpu()
        while image.ndim > 2:
            image = image[0]
        if image.ndim == 1:
            image = image.unsqueeze(0)
        return image.numpy()

    def _save_reconstruction_plot(self, output_tensor, target_tensor, save_path, title):
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        output_img = self._to_2d_image(output_tensor)
        target_img = self._to_2d_image(target_tensor)
        diff_img = output_img - target_img

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        vmin = min(float(np.min(output_img)), float(np.min(target_img)))
        vmax = max(float(np.max(output_img)), float(np.max(target_img)))

        im0 = axes[0].imshow(target_img, cmap="gray", vmin=vmin, vmax=vmax)
        axes[0].set_title("Target")
        axes[0].axis("off")
        fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

        im1 = axes[1].imshow(output_img, cmap="gray", vmin=vmin, vmax=vmax)
        axes[1].set_title("Reconstruction")
        axes[1].axis("off")
        fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

        im2 = axes[2].imshow(diff_img, cmap="coolwarm")
        axes[2].set_title("Difference")
        axes[2].axis("off")
        fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(save_path, dpi=200)
        plt.close(fig)


    def main(self):
        x_true = self.upper_level_obj.x_true
        self.loss_hist = []
        pbar = trange(self.max_iter, leave=False, position=0)
        for i in pbar:
            output = self.lower_level_obj(beta=self.beta, lambda_=self.lambda_, num_iterations=self.LL_iter)
            output = intensity_com(output, x_true)
            r_bin = (self.beta * (1 - self.beta)).sum(dim=-1).mean()
            mse= self.upper_level_obj(output)
            self.loss.append(mse.item())
            lam = binary_penalty_weight(i, self.max_iter, lambda_max=10)
            loss = mse + lam * r_bin
            self.loss_hist.append(loss.item())
            p_ = self.jacobian(output, self.beta) + lam * (1 - 2 * self.beta)
            self.beta = proj_simplex_q(self.beta - self.bta_coeff * p_, self.K, True)
            pbar.set_description(
                f"mse_loss={mse.item():.6f}"
            )
            if i % 5 == 0:
                self._save_training_snapshot(i, output, x_true, self.beta)
        self._plot_training_history()
        return 


    def proj_simplex_q(self, x, q, flag_stor):
        return proj_simplex_q(x, q, flag_stor)

    def jacobian_autodiff(self, x, beta):
        # Compute d/d beta of MSE(x(beta), x_true) where x(beta) is the LL solver output
        beta_for_grad = beta.clone().detach().requires_grad_(True)

        # x_recon = self.call_LL_solver(beta_for_grad, self.lambda_, self.LL_iter)
        # # x_recon = self.call_LL_solver(beta_for_grad)
        x_recon = self.lower_level_obj(beta=beta_for_grad, lambda_=self.lambda_, num_iterations=self.LL_iter)

        mse = self.upper_level_obj(x_recon)

        grad_beta = torch.autograd.grad(mse, beta_for_grad, retain_graph=False, create_graph=False, allow_unused=True)[0]
        if grad_beta is None:
            grad_beta = torch.zeros_like(beta_for_grad)
        return grad_beta.detach()



def binary_penalty_weight(step, total_steps, lambda_max):
    t0 = 0.4 * total_steps
    t1 = 0.8 * total_steps

    if step < t0:
        return 0.0
    elif step < t1:
        return lambda_max * (step - t0) / (t1 - t0)
    else:
        return lambda_max

def lsqr_solve(A, beta, y_, max_iter=200, tol=1e-6, x0=None, damp=0.0):
    """
    Solve min_x || M x - y_ ||_2 using SciPy's LSQR, where M x = A.T(beta * x).
    Supports Tikhonov damping via 'damp'.
    """

    device = y_.device
    dtype = y_.dtype

    # Build LinearOperator for M and M^T in numpy space
    out_shape = A.range_shape  # x lives in range space of A (tuple)
    in_shape = A.domain_shape  # y_ lives in domain of M (tuple)

    x_size = int(np.prod(out_shape))
    y_size = int(np.prod(in_shape))

    def mv(v_np):
        v_t = torch.from_numpy(v_np).to(device=device, dtype=dtype).view(out_shape)
        y_t = A.T(beta * v_t)
        return y_t.detach().cpu().numpy().reshape(-1)

    def rmv(u_np):
        u_t = torch.from_numpy(u_np).to(device=device, dtype=dtype).view(in_shape)
        v_t = beta * A(u_t)
        return v_t.detach().cpu().numpy().reshape(-1)

    M = LinearOperator((y_size, x_size), matvec=mv, rmatvec=rmv)

    y_np = y_.detach().cpu().numpy().reshape(-1)
    result = sp_lsqr(M, y_np, damp=damp, atol=tol, btol=tol, iter_lim=max_iter)
    x_np = result[0]
    x_t = torch.from_numpy(x_np).to(device=device, dtype=dtype).view(out_shape)
    return x_t
    
def intensity_com(a, b):
    return a * (a*b).sum()/(a*a).sum()
