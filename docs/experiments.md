# Experiment guide

[Home](../README.md) · [CPU comparison](../examples/compare_2d.py) · [1D inversion](../examples/invert_1d.py)

## From a survey to two inversions

The [2D example](../examples/compare_2d.py) uses the built-in `create_commemi_2d1` grid with the conductive block moved to a nominal depth of 10–30 km. The background resistivity is 100 Ω m and the block resistivity is 10 Ω m. The figure shows the discretized cells. Seven surface stations span −15 to +15 km and six frequencies span 1 Hz to 0.001 Hz.

1. Generate observations once with seed 123. Save both `obs_data` and `data_std`. Each component has shape `(n_frequency, n_station)`.
2. Give each inverter its own copy of those tensors and the same noise floor. Start both at 0.01 S/m. Keep the grid, masking and reference model identical.
3. Fit the data with `mode="6dot"` and `mode="mse"`. The example uses a fixed regularization weight of 0.1 and a learning rate of 0.03. These are demonstration settings.
4. Predict the response again after the last optimizer update. The epoch history records the fit **before** that update.

| Quantity | What it measures | Interpretation |
| --- | --- | --- |
| Data RMS | Root mean square of standardized residuals over valid observations | Depends on uncertainties, floors and contamination |
| Model RMSE | Root mean square error of log₁₀ resistivity over subsurface cells | Lower means closer cell values to the known model |
| SSIM | Structural similarity of the two subsurface log₁₀ resistivity sections | Higher means more similar structure |

A shifted observation can be fitted by introducing a spurious structure. Inspect the recovered model and station fits together. Field profiles generally lack a known subsurface model for computing recovery scores.

### Choosing a data term

- `6dot` combines normalized log frequency, position, TE log resistivity, TE phase, TM log resistivity and TM phase in each point. `MT2DInverterWeightedCost` weights the frequency and station coordinates with `w_f` and `w_s`. Its default `w_d` for the four response coordinates is `(34.38, 1, 34.38, 1)`. See [the ground cost](../src/mt2d_inv/inversion/weighted_cost.py).
- `3dot` forms one cloud per response component using frequency, position and that response.
- `mse` evaluates weighted residuals at the original frequency and station indices.

For Sinkhorn, `ot_options={"reach": None}` selects balanced matching. A positive `reach` allows unbalanced matching. Record `blur`, `reach`, the ground-cost weights, and the data loss scale when comparing runs. A shared numerical regularization coefficient can have different effects because the objectives have different scales.

## Static shift

The synthetic generator applies a real multiplier to impedance **before** adding noise. With log shift `s`, the impedance multiplier is `10**s` and the apparent resistivity multiplier is `10**(2*s)`. A positive real multiplier leaves noiseless phase unchanged. For `s = 0.15` these factors are approximately 1.413 and 1.995. The [regression tests](../tests/test_synthetic_data.py) check both polarizations.

For an inverter with `sig_true` and its forward operator set, choose one of these calls.

```python
# Fixed shift at the fourth station (zero-based index 3).
inv.create_synthetic_data(
    noise_level=0.01,
    shift_station_indices=[3],
    static_shift_log={"xy": 0.15, "yx": 0.15},
)
```

```python
# Select a random subset and draw Gaussian log10 impedance multipliers.
inv.create_synthetic_data(
    noise_level=0.01,
    static_shift_std=0.15,
    shift_modes=("xy", "yx"),
    shift_stations="random",
    shift_ratio=0.2,
)
```

- A scalar fixed shift applies to the selected stations. For all stations, pass `shift_stations="all"`. A full vector supplies one exponent per station, with zero denoting no shift.
- `static_shift_std` is a standard deviation in log₁₀ impedance. Fixed values take precedence for their specified modes. Check `shift_station_ids` and `static_shift_factors` for the shifts actually applied.
- `true_data_no_shift` contains clean responses. `obs_data_no_shift` and `obs_data` use separate noise draws. For a paired comparison, reuse the same `obs_data` across methods.
- `noise_type` accepts `"gaussian"`, `"nongaussian"` (Gaussian plus outliers), or `"student_t"` (degrees of freedom greater than two). The relative noise level applies to each real and imaginary impedance component.

## Notebook index

Use the kernel from the environment where you installed `.[dev]`. The notebooks contain saved outputs from earlier runs. Record the exact Git commit and parameters when rerunning them.

| Collection | Cases | Notes |
| --- | --- | --- |
| [Convergence](../tests/synthetic/convergence/) | 2 | Two 21-station models with 1% noise. In the 2D-1 notebook, OT and MSE specify 300 and 500 epochs respectively. |
| [Noise comparison](../tests/synthetic/noise_compare/) | 12 | Choose 2D-1 or 2D-4, OT or MSE, and a noise level of 0.01, 0.02 or 0.04. |
| [Random static shift](../tests/synthetic/random_static/) | 7 | Two models with requested station fractions of 0.10, 0.15 and 0.20, plus a [short 2D-4 check](../tests/synthetic/random_static/commemi_2d4_test.ipynb). Counts are rounded to whole stations. |
| [AKBST AMT line L08](../tests/AKBST-AMT-L08/) | 2 | [OT](../tests/AKBST-AMT-L08/ot.ipynb) and [MSE](../tests/AKBST-AMT-L08/mse.ipynb) |
| [Cascadia](../tests/Cascadia/) | 2 | [OT](../tests/Cascadia/ot.ipynb) and [MSE](../tests/Cascadia/mse.ipynb) |

For a timing study, fix the hardware, data and stopping criterion and record elapsed time as well as the executed epoch count. For a robustness study, pair the noise realizations and reserve separate seeds for evaluating tuned parameters.

## Field data

Obtain the matching EDI input files separately. Update `EDI_DIR` in each field notebook and verify impedance units, magnetic declination, station order and strike convention. The following call assumes a strike of 45° relative to true north for illustration. Substitute a value appropriate to your profile.

```python
from mt2d_inv.data_prep import PrepareData

prep = PrepareData(
    edi_dir="path/to/edi",
    edi_impedance_unit="mv/km/nt",
    n_freq_target=20,
    freq_min_hz=1e-4,
    freq_max_hz=1e4,
)
freqs, stations, data_dict = prep.run_all_simple(rotate=True, strike_true_deg=45.0)
```

`run_all_simple` already exports the tensors. Construct an inverter with the returned `freqs` and `stations` and a grid covering the profile, then use `inv.load_obs_data(data_dict, noise_floor=...)` with a justified relative floor. The export preserves missing samples as NaNs. Inspect coverage before fitting.

## Save and compare runs

After `run_inversion`, save the inverter with the [experiment logger](../src/mt2d_inv/io/experiment.py). Give paired runs distinct names.

```python
from mt2d_inv.io import ExperimentLogger

logger = ExperimentLogger(model_tag="commemi_2d1", output_root="test_results")
run_dir = logger.save_from_inverter(inv, run_name="ot", save_figures=False)
```

The directory `test_results/<model_tag>/<timestamp>_<run_name>/` contains configuration, timing and metadata JSON files, `history.csv` and `summary.csv`. Check `static_shift.json` for shift metadata, `final_model.npz` for conductivity and grid arrays, and `apparent_resistivity.npz` for response arrays. When copying observations to a fresh inverter, preserve the original survey's shift settings alongside the run. The quick example prints its scores without creating a run directory.

| Plot in [mt2d_inv.plotting](../src/mt2d_inv/plotting/) | Inputs |
| --- | --- |
| `plot_model_comparison(inv)` | True and recovered log₁₀ resistivity sections |
| `plot_data_fitting(inv, station_indices=[3])` | Station response curves |
| `plot_ot_mse_convergence(history_ot, history_mse)` | Both loss histories, with OT monitoring enabled for the distance curve |
| `plot_ot_mse_pseudosection_from_npz(npz_ot, npz_mse)` | Two saved response archives |
| `plot_rho_fitting_from_npz(npz_ot, npz_mse, station_idx=3)` | The same two archives and a station index |

## Source map

| Package | Entry points |
| --- | --- |
| [mt1d_inv](../src/mt1d_inv/) | `MT1DInverter` for layered inversion. The conductivity vector includes the half-space and has one more value than the finite-layer thickness vector. |
| [mt2d_inv.models](../src/mt2d_inv/models.py) | `MT2DTrueModels` builds grids and synthetic conductivity models. |
| [mt2d_inv.forward](../src/mt2d_inv/forward/) | `MT2DFD_Torch` solves the TE and TM finite-difference problems. |
| [mt2d_inv.inversion](../src/mt2d_inv/inversion/) | `MT2DInverter` and `MT2DInverterWeightedCost` combine data preparation, losses, regularization and metrics. |
| [mt2d_inv.data_prep](../src/mt2d_inv/data_prep/) | `PrepareData` reads EDI, cleans measurements and projects profiles. |
| [mt2d_inv.io](../src/mt2d_inv/io/) | `ExperimentLogger` and checkpoint utilities. |
| [mt2d_inv.plotting](../src/mt2d_inv/plotting/) | Model sections, convergence, data fits and pseudosections. |
