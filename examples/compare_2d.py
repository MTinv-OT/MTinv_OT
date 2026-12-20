"""Run a small paired 2D inversion on CPU, without notebooks or field data."""

import argparse
import math
from pathlib import Path

import torch

from mt2d_inv import MT2DInverterWeightedCost, MT2DTrueModels


def make_inverter():
    # A shallower variant of the built-in 2D-1 example. Coordinates are in m.
    yn, zn, nza, sigma = MT2DTrueModels.create_commemi_2d1(
        device="cpu", z_top_m=10_000.0, z_bottom_m=30_000.0,
    )
    inv = MT2DInverterWeightedCost(
        yn=torch.as_tensor(yn), zn=torch.as_tensor(zn), nza=nza,
        freqs=torch.logspace(0, -3, 6), stations=torch.linspace(-15_000, 15_000, 7),
        device="cpu", random_seed=123, data_loss_scale=30.0,
        ot_options={"blur": 0.01, "reach": 0.05},
    )
    inv.sig_true = sigma
    inv.set_forward_operator()
    return inv


def compare(epochs, figure=None):
    survey = make_inverter()
    survey.create_synthetic_data(
        noise_level=0.01, noise_type="gaussian",
        shift_station_indices=[3], static_shift_log={"xy": 0.15, "yx": 0.15},
    )
    if figure is not None:
        plot_survey(survey, figure)

    # Generate noise only once. Give each run its own data and optimizer state.
    results = {}
    for mode in ("6dot", "mse"):
        inv = make_inverter()
        inv.load_obs_data(
            {
                "obs_data": {k: v.clone() for k, v in survey.obs_data.items()},
                "data_std": {k: v.clone() for k, v in survey.data_std.items()},
            },
            noise_floor=survey.noise_level,
        )
        inv.initialize_model(initial_sigma=0.01)
        inv.run_inversion(
            n_epochs=epochs, mode=mode, lr=0.03, current_lambda=0.1,
            use_adaptive_lambda=False, compute_lambda_grads_every_epoch=True,
            monitor_ot_distance=False, rms_chi2_stop=0.0,
        )
        # History records the fit before each optimizer step. Evaluate again
        # so all reported quantities describe the same final model.
        with torch.no_grad():
            pred = inv.forward_operator(inv.get_sigma_full())
            rms = inv.compute_rms_chi2(pred)
            recovery = inv.compute_recovery_rate()
        values = (rms, recovery["rmse"], recovery["ssim"])
        if not all(math.isfinite(value) for value in values):
            raise RuntimeError(f"Non-finite {mode} result: {values}")
        results[mode] = values
    return results


def plot_survey(survey, path):
    """Plot the actual input model and the TE curve at the shifted station."""
    from matplotlib.colors import ListedColormap
    from matplotlib.figure import Figure

    ink, teal, orange = "#142F49", "#007A79", "#C65022"
    fig = Figure(figsize=(10.8, 3.9), layout="constrained")
    model, curve = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.15]})
    for ax in (model, curve):
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#90A4B4")
        ax.tick_params(colors=ink, length=3)
        ax.xaxis.label.set_color(ink)
        ax.yaxis.label.set_color(ink)

    station = survey.shift_station_ids[0]
    positions = survey.stations.numpy() / 1000
    earth = survey.sig_true[survey.nza:].numpy()
    model.pcolormesh(survey.yn.numpy() / 1000, survey.zn[survey.nza:].numpy() / 1000,
                     1 / earth, cmap=ListedColormap([teal, "#DBEAF2"]))
    model.scatter(positions, [0] * len(positions), marker="v", color=ink, s=45, clip_on=False)
    model.scatter(positions[station], 0, marker="v", color=orange, s=85, clip_on=False)
    model.set(xlim=(-20, 20), ylim=(40, 0), xlabel="Profile position (km)", ylabel="Depth (km)")
    model.text(-16.5, 8, "100 Ω m", color=ink, weight="bold")
    model.text(0, 20, "10 Ω m", rotation=90, color="white", va="center", ha="center", weight="bold")
    model.set_title("A    Synthetic resistivity model", loc="left", pad=16, color=ink, weight="bold")

    period = 1 / survey.freqs.numpy()
    clean = survey.true_data_no_shift["rhoxy"][:, station].numpy()
    factor = survey.static_shift_factors["xy"][station].item()
    curve.set_axisbelow(True)
    curve.grid(axis="y", color="#DBE5EC")
    curve.semilogx(period, clean, "o-", color=teal, lw=2, ms=5, label="Unshifted")
    curve.semilogx(period, clean * factor**2, "--", color=orange, lw=2, label="Shifted")
    curve.scatter(period, survey.obs_data["rhoxy"][:, station].numpy(), color=orange,
                  edgecolor="white", s=55, zorder=3, label="Shifted + noise")
    curve.set(xlabel="Period (s)", ylabel="Apparent resistivity (Ω m)", ylim=(40, 250))
    curve.legend(loc="upper center", ncol=3, frameon=False, fontsize=9, columnspacing=1.1)
    curve.set_title("B    TE response at the central station", loc="left", pad=16,
                    color=ink, weight="bold")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=1, help="Updates per method (default 1)")
    parser.add_argument("--figure", type=Path, help="Write a plot of the input survey, e.g. survey.png")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    torch.set_num_threads(1)
    scores = compare(args.epochs, args.figure)
    print("\nFinal model      Data RMS    log10(rho) RMSE       SSIM")
    for name, (rms, rmse, ssim) in scores.items():
        print(f"{name:<12} {rms:12.4f} {rmse:18.5f} {ssim:10.5f}")
