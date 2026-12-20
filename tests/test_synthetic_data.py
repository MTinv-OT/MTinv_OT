"""Check observation physics and array layout independently of the FD solver."""

import pytest
import torch

from mt2d_inv import MT2DInverter


@pytest.fixture
def survey():
    inv = MT2DInverter(
        yn=torch.arange(5.0),
        zn=torch.arange(4.0),
        nza=1,
        freqs=torch.tensor([1.0, 0.1]),
        stations=torch.tensor([1.0, 2.0, 3.0]),
        device="cpu",
        random_seed=42,
    )
    inv.sig_true = torch.full((3, 4), 0.01)
    # Prescribe distinct, nonzero complex impedances on a 2 x 3 survey.
    z = torch.arange(1.0, 7.0).reshape(2, 3) * (1 - 1j)
    inv.forward_operator = lambda sigma: {"Zxy": z, "Zyx": -2 * z}
    return inv


@pytest.mark.parametrize("noise_type", ["gaussian", "nongaussian", "student_t"])
def test_one_observation_per_frequency_and_station(survey, noise_type):
    survey.create_synthetic_data(
        noise_level=0.02, noise_type=noise_type, shift_station_indices=[1],
        static_shift_log={"xy": 0.15}, outlier_frac=0.5,
    )
    for mapping in (survey.obs_data, survey.obs_data_no_shift, survey.data_std):
        for value in mapping.values():
            assert value.shape == (2, 3)
            assert torch.isfinite(value).all()
    assert survey._rms_chi2_n_data == 2 * 3 * 4


@pytest.mark.parametrize("noise_type", ["gaussian", "student_t"])
def test_static_shift_scales_resistivity_and_preserves_phase(survey, noise_type):
    survey.create_synthetic_data(
        noise_level=0, noise_type=noise_type,
        shift_station_indices=[1], static_shift_log={"xy": 0.15, "yx": -0.1},
    )
    assert survey.shift_station_ids == [1]
    for mode, exponent in (("xy", 0.15), ("yx", -0.1)):
        ratio = torch.tensor([1.0, 10 ** (2 * exponent), 1.0])
        clean = survey.true_data_no_shift
        torch.testing.assert_close(survey.obs_data["rho" + mode], clean["rho" + mode] * ratio)
        torch.testing.assert_close(survey.obs_data["phs" + mode], clean["phs" + mode])


def test_zero_shift_does_not_report_affected_stations(survey):
    survey.create_synthetic_data(shift_stations="all", static_shift_log={"xy": 0.0})
    assert survey.shift_station_ids == []
    assert survey.n_shift_stations == 0
    assert survey.shift_fraction_actual == 0.0
    assert not survey.shift_mask.any()


def test_per_station_shifts_require_one_value_per_station(survey):
    with pytest.raises(ValueError, match="number of stations"):
        survey.create_synthetic_data(static_shift_log={"xy": [0.2, 0.0]})
