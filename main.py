import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from OED_ import OED

torch.random.manual_seed(19)
np.random.seed(19)

PHANTOM_ASSET_DIR = Path(__file__).resolve().parent / "assets" / "phantoms"


def get_default_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_device(device_name):
    if device_name == "auto":
        return get_default_device()
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but no CUDA device is available.")
    return torch.device(device_name)


class UpperLevelObjective(nn.Module):
    def __init__(self, lower_level_obj, x_true):
        super().__init__()
        self.x_true = x_true.float()

    def forward(self, x):
        return 0.5 * torch.linalg.norm(x - self.x_true) ** 2


def create_phantom(arr_size):
    """Create the electronic phantom from alpha-mask PNG assets."""
    phantom = torch.zeros(arr_size, dtype=torch.float32)
    thickness = 30
    image_layers = (
        {
            "filename": "electronic_layer_depth45.png",
            "depth": 45,
            "start": (25, 25),
            "clear_region": (slice(65, 145), slice(69, 130)),
        },
        {
            "filename": "electronic_layer_depth05.png",
            "depth": 5,
            "start": (25, 25),
        },
    )

    for layer in image_layers:
        image_path = PHANTOM_ASSET_DIR / layer["filename"]
        if not image_path.exists():
            raise FileNotFoundError(
                f"Missing phantom asset: {image_path}. "
                "Expected PNG masks under assets/phantoms/."
            )

        image_array = np.array(Image.open(image_path))[:, :, 3].copy()
        clear_region = layer.get("clear_region")
        if clear_region is not None:
            image_array[clear_region] = 0

        image_tensor = torch.from_numpy(image_array).to(dtype=phantom.dtype)
        depth = layer["depth"]
        row_start, col_start = layer["start"]
        row_end = row_start + image_tensor.shape[0]
        col_end = col_start + image_tensor.shape[1]
        phantom[
            depth : depth + thickness,
            row_start:row_end,
            col_start:col_end,
        ] = image_tensor.unsqueeze(0)

    return phantom


def create_2d_square_phantom(size=100):
    """Create a 2D square phantom with a centered high-intensity block."""
    phantom = np.zeros((1, size, size), dtype=np.float32)
    center = size // 2
    quarter_size = size // 4
    start_idx = center - quarter_size
    end_idx = center + quarter_size
    phantom[0, start_idx:end_idx, start_idx:end_idx] = 1.0
    return phantom


def make_geometries_2d(num_views, num_pixels, pixel_size=0.01):
    import tomosipo as ts

    object_shape = (1, num_pixels, num_pixels)
    projection_geometry = ts.cone(
        angles=1,
        shape=(1, 2 * num_pixels),
        size=(pixel_size, 2 * num_pixels * pixel_size),
        src_det_dist=2,
        src_orig_dist=2,
    )
    volume_geometry = ts.volume(
        shape=object_shape,
        pos=(0, 0, 0),
        size=(pixel_size, num_pixels * pixel_size, num_pixels * pixel_size),
    )
    rot_phi = ts.rotate(
        pos=(0, 0, 0),
        axis=(1, 0, 0),
        angles=np.linspace(0, 2 * np.pi, num_views),
    )
    return ts.operator(rot_phi * volume_geometry, projection_geometry)


def make_grid_source_operator(
    volume_shape,
    voxel_size=1.0,
    source_grid_shape=(6, 6),
    source_grid_range=(600.0, 600.0),
    source_to_object_dist=1500.0,
    object_to_detector_dist=1500.0,
    detector_shape=None,
):
    """Build a cone-beam operator for a planar source grid with fixed detector orientation."""
    import tomosipo as ts

    volume_shape = tuple(volume_shape)
    detector_shape = tuple(detector_shape or volume_shape[1:])

    volume_size = tuple(voxel_size * dim for dim in volume_shape)
    detector_size = tuple(voxel_size * dim for dim in detector_shape)
    detector_pixel_v = detector_size[0] / detector_shape[0]
    detector_pixel_u = detector_size[1] / detector_shape[1]

    volume_geometry = ts.volume(shape=volume_shape, pos=(0, 0, 0), size=volume_size)

    source_y = np.linspace(-source_grid_range[0] / 2, source_grid_range[0] / 2, source_grid_shape[0])
    source_x = np.linspace(-source_grid_range[1] / 2, source_grid_range[1] / 2, source_grid_shape[1])
    src_pos = np.array(
        [(-source_to_object_dist, y_pos, x_pos) for y_pos in source_y for x_pos in source_x],
        dtype=np.float32,
    )
    det_pos = np.array(
        [(object_to_detector_dist, 0.0, 0.0) for _ in range(src_pos.shape[0])],
        dtype=np.float32,
    )

    num_positions = src_pos.shape[0]
    det_v = np.tile(np.array([[0.0, detector_pixel_v, 0.0]], dtype=np.float32), (num_positions, 1))
    det_u = np.tile(np.array([[0.0, 0.0, detector_pixel_u]], dtype=np.float32), (num_positions, 1))

    projection_geometry = ts.cone_vec(
        shape=detector_shape,
        src_pos=src_pos,
        det_pos=det_pos,
        det_v=det_v,
        det_u=det_u,
    )
    return ts.operator(volume_geometry, projection_geometry)


def build_experiment(args, device):
    experiment_name = args.experiment.lower()
    if experiment_name == "square":
        num_views = args.square_views
        num_pixels = args.square_size
        x_gt = torch.from_numpy(create_2d_square_phantom(size=num_pixels)).to(device)
        operator = make_geometries_2d(num_views, num_pixels, pixel_size=args.square_pixel_size)
        return x_gt, operator, num_views

    if experiment_name == "electronic":
        arr_size = tuple(args.electronic_shape)
        num_views = args.source_grid_shape[0] * args.source_grid_shape[1]
        x_gt = create_phantom(arr_size).to(device)
        x_gt /= x_gt.max().clamp_min(1e-12)
        operator = make_grid_source_operator(
            volume_shape=arr_size,
            voxel_size=args.electronic_voxel_size,
            source_grid_shape=tuple(args.source_grid_shape),
            source_grid_range=tuple(args.source_grid_range),
            source_to_object_dist=args.source_to_object_dist,
            object_to_detector_dist=args.object_to_detector_dist,
            detector_shape=arr_size[1:],
        )
        return x_gt, operator, num_views

    raise ValueError(f"Unknown experiment: {experiment_name}")


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Run bilevel source-design optimization experiments.")
    parser.add_argument(
        "--experiment",
        choices=("square", "electronic"),
        default="electronic",
        help="Select the built-in experiment setup.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Execution device. 'auto' uses CUDA when available.",
    )
    parser.add_argument(
        "--postfix",
        default="test",
        help="Subdirectory name used under direct-beta/ for outputs.",
    )
    parser.add_argument(
        "--sparsity-budget",
        type=int,
        default=10,
        help="Target sparsity budget K used in the beta projection step.",
    )
    parser.add_argument(
        "--square-size",
        type=int,
        default=100,
        help="Square phantom width/height in pixels for the square experiment.",
    )
    parser.add_argument(
        "--square-views",
        type=int,
        default=49,
        help="Number of projection views for the square experiment.",
    )
    parser.add_argument(
        "--square-pixel-size",
        type=float,
        default=0.01,
        help="Physical pixel size used by the square geometry.",
    )
    parser.add_argument(
        "--electronic-shape",
        type=int,
        nargs=3,
        metavar=("DEPTH", "HEIGHT", "WIDTH"),
        default=(80, 250, 250),
        help="3D phantom shape for the electronic experiment.",
    )
    parser.add_argument(
        "--electronic-voxel-size",
        type=float,
        default=0.01,
        help="Physical voxel size used by the electronic geometry.",
    )
    parser.add_argument(
        "--source-grid-shape",
        type=int,
        nargs=2,
        metavar=("ROWS", "COLS"),
        default=(6, 6),
        help="Source-grid shape for the electronic experiment.",
    )
    parser.add_argument(
        "--source-grid-range",
        type=float,
        nargs=2,
        metavar=("HEIGHT", "WIDTH"),
        default=(6.0, 6.0),
        help="Physical span covered by the source grid.",
    )
    parser.add_argument(
        "--source-to-object-dist",
        type=float,
        default=15.0,
        help="Distance from source plane to object center.",
    )
    parser.add_argument(
        "--object-to-detector-dist",
        type=float,
        default=0.0,
        help="Distance from object center to detector plane.",
    )
    return parser


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    device = parse_device(args.device)
    from recon import LowerLevelObjective as ReconLowerLevelObjective

    x_gt, operator, num_views = build_experiment(args, device)
    y = operator(x_gt)

    beta = torch.ones((1, num_views, 1), device=device)
    lower_level_obj = ReconLowerLevelObjective(operator, y.to(device), "smooth").to(device)
    upper_level_obj = UpperLevelObjective(lower_level_obj, x_gt).to(device)

    model = OED(
        beta,
        lower_level_obj,
        upper_level_obj,
        args.sparsity_budget,
        num_views,
        save_postfix=args.postfix,
    )
    model.main()


if __name__ == "__main__":
    main()
