import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


def plot_beta_circle(beta, save_path=None, title="Beta angle positions", n_large=10):
    b = beta.detach().cpu().view(-1).numpy()
    num_positions = b.shape[0]
    angles = np.linspace(0, 2 * np.pi, num_positions, endpoint=False)
    x_pts = np.cos(angles)
    y_pts = np.sin(angles)

    fig, ax = plt.subplots(figsize=(5, 5))
    unit_circle = plt.Circle((0, 0), 1.0, fill=False, linestyle="--", alpha=0.5)
    ax.add_artist(unit_circle)

    sizes = np.full(num_positions, 60.0)
    if num_positions > 0 and n_large > 0:
        k = min(n_large, num_positions)
        large_idx = np.argsort(b)[-k:]
        sizes[large_idx] = 360.0

    scatter = ax.scatter(x_pts, y_pts, c=b, s=sizes, cmap="viridis", edgecolors="k")
    cbar = fig.colorbar(scatter, fraction=0.046, pad=0.04)
    cbar.set_label("beta")

    ax.set_aspect("equal", "box")
    ax.set_xlim([-1.1, 1.1])
    ax.set_ylim([-1.1, 1.1])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title)

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def load_beta_from_checkpoint(checkpoint_path):
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "beta" not in state:
        raise KeyError(f"Checkpoint does not contain a 'beta' entry: {checkpoint_path}")
    return torch.as_tensor(state["beta"]).detach()


def keep_topk(beta, top_k):
    beta_flat = beta.view(-1)
    k = min(top_k, beta_flat.numel())
    topk_indices = torch.topk(beta_flat, k=k).indices

    beta_topk = torch.zeros_like(beta_flat)
    beta_topk[topk_indices] = 1.0
    return beta_topk.view_as(beta)


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Plot optimized beta weights on a unit circle.")
    parser.add_argument(
        "checkpoint",
        nargs="?",
        default="OED_test.pt",
        help="Path to a saved training state containing a 'beta' tensor.",
    )
    parser.add_argument(
        "--output",
        default="optimal_angles.png",
        help="Path for the generated figure.",
    )
    parser.add_argument(
        "--title",
        default="Beta angle positions",
        help="Figure title.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="If provided, binarize beta by keeping only the top-k entries.",
    )
    parser.add_argument(
        "--n-large",
        type=int,
        default=10,
        help="Number of largest beta values to emphasize visually.",
    )
    return parser


def main():
    args = build_arg_parser().parse_args()

    beta = load_beta_from_checkpoint(args.checkpoint)
    if args.top_k is not None:
        beta = keep_topk(beta, args.top_k)

    plot_beta_circle(beta, save_path=args.output, title=args.title, n_large=args.n_large)


if __name__ == "__main__":
    main()
