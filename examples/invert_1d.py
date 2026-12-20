"""CPU example for a 1D model with two finite layers and a half-space."""

import argparse
import math

import torch

from mt1d_inv import MT1DInverter


def invert(epochs):
    thickness = torch.tensor([500.0, 1000.0], dtype=torch.float32)  # m
    conductivity = torch.tensor([0.01, 0.001, 0.1], dtype=torch.float32)  # S/m
    inv = MT1DInverter(device="cpu", use_sinkhorn=True)
    inv.generate_synthetic_data(
        true_dz=thickness, true_sig=conductivity, noise_level=0.05, seed=42,
    )
    inv.initialize_model(
        n_layers=len(conductivity), total_depth=thickness.sum().item(), initial_sig=0.01,
    )
    inv.setup_constraints(constraint_type="roughness", use_occam_constraint=True)
    inv.setup_optimizer(lr=0.01)
    history = inv.run_inversion(num_epochs=epochs, use_adaptive_lambda=True)
    if not history or not math.isfinite(history[-1]["total_loss"]):
        raise RuntimeError("The 1D inversion did not produce a finite loss.")
    return inv


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=2, help="Maximum optimizer steps")
    parser.add_argument("--plot", action="store_true", help="Show data and model fits")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    torch.set_num_threads(1)
    result = invert(args.epochs)
    if args.plot:
        import matplotlib.pyplot as plt

        result.plot_data_fit()
        result.plot_model_comparison()
        plt.show()
