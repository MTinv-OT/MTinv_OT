# MTinv_OT

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22636468.svg)](https://doi.org/10.5281/zenodo.22636468)
[![CPU tests](https://github.com/MTinv-OT/MTinv_OT/actions/workflows/cpu-tests.yml/badge.svg)](https://github.com/MTinv-OT/MTinv_OT/actions/workflows/cpu-tests.yml)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE.txt)

**Magnetotelluric modeling and inversion in PyTorch.** Compare Sinkhorn optimal transport (OT) and mean squared error (MSE) on layered 1D Earth models and 2D TE/TM profiles. The toolbox includes a differentiable finite-difference solver, synthetic noise and static shifts, EDI preparation, and model recovery diagnostics.

[中文快速入门](docs/quickstart-zh.md) · [Examples](examples/) · [Experiment guide](docs/experiments.md) · [Source map](docs/experiments.md#source-map) · [Citation](#citation)

![A conductive block beneath seven MT stations. At the central station a static shift nearly doubles TE apparent resistivity at every period.](docs/survey.png)

*Input to the [paired 2D example](examples/compare_2d.py). The orange station has a frequency-independent impedance multiplier of 10<sup>0.15</sup>. Its apparent resistivity increases by a factor of about two before noise is added. Dots on the dashed curve show the noisy observations.*

## Run on CPU

Use Python 3.10 or newer in a fresh virtual environment. If you need a particular [PyTorch build](https://pytorch.org/get-started/locally/), install it in that environment first.

```bash
git clone https://github.com/MTinv-OT/MTinv_OT.git
cd MTinv_OT
python -m pip install -e .
python examples/compare_2d.py
```

The script generates one survey with 6 frequencies, 7 stations and 1% Gaussian impedance noise. It gives **the same observations, uncertainties and initial model** to two independent runs. No field files, Jupyter server or GPU are required.

The final table reports normalized data RMS, model RMSE in log₁₀ resistivity and structural similarity (SSIM). The two model metrics exclude air cells. One update per method checks the installation. For a longer run and a plot of the inputs, use

```bash
python examples/compare_2d.py --epochs 20 --figure test_results/survey.png
```

The example uses unbalanced 6D Sinkhorn OT (`reach=0.05`) and weighted MSE. Their objectives use different scales. Use the common diagnostics, repeat across seeds, and report the stopping rules before drawing conclusions about performance.

## Choose a workflow

| Goal | Starting point | What to expect |
| --- | --- | --- |
| Invert a layered Earth | [1D example](examples/invert_1d.py) | Two finite layers, a half-space and an Occam-style roughness constraint |
| Compare convergence | [COMMEMI 2D-1](tests/synthetic/convergence/commemi_2d1_21-ot-mse-noise0.01.ipynb) · [2D-4](tests/synthetic/convergence/commemi_2d4_21-ot-mse-noise0.01.ipynb) | OT and MSE on a common survey |
| Vary Gaussian noise | [Noise comparisons](tests/synthetic/noise_compare/) | 1%, 2% and 4% impedance noise |
| Shift a subset of stations | [Random shifts](tests/synthetic/random_static/) · [Fixed shifts](docs/experiments.md#static-shift) | Select stations and change TE and TM independently |
| Prepare field data | [AKBST AMT line L08](tests/AKBST-AMT-L08/) · [Cascadia](tests/Cascadia/) | Obtain the EDI files separately and set `EDI_DIR` in each notebook |
| Save and compare runs | [Logging and plots](docs/experiments.md#save-and-compare-runs) | Histories, configuration, model arrays and data-fit plots |

Run the [1D example](examples/invert_1d.py) in its own Python process. Importing `mt2d_inv` sets the default PyTorch floating-point type to float64, while the 1D module uses float32 in parts of its calculations.

```bash
python examples/invert_1d.py
python examples/invert_1d.py --epochs 800 --plot
```

## Notebooks and tests

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m jupyter lab
```

Open a notebook under [tests/](tests/) with a kernel from the same environment. The automated tests check observation shapes, static-shift physics and the weighted OT ground cost. The [CPU workflow](.github/workflows/cpu-tests.yml) also runs both examples against a non-editable installation. The longer research notebooks are run separately.

For a reproducible comparison, save the Git commit, environment, random seed, noise and shift settings, optimizer parameters, and the actual number of iterations. See the [experiment guide](docs/experiments.md) for units, notebook differences and output files.

## Citation

Please cite the [Zenodo record](https://doi.org/10.5281/zenodo.22636468) and identify the release or Git commit used in your work. [CITATION.cff](CITATION.cff) contains the software citation metadata.

**Authors**  Xinran Liu, Xuanzhang Chen, Bo Yang, Ziyu Tang

**Contact**  [Xinran Liu](mailto:xinran.liu@zju.edu.cn) · [Bo Yang](mailto:bo.yang@zju.edu.cn)

[MIT License](LICENSE.txt) · [Release notes](RELEASE_NOTES.md)
