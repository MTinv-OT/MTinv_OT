"""Weighted Sinkhorn OT cost for 2D inversion.

``make_weighted_cost_fn`` builds the weighted OT ground cost used by
``MT2DInverterWeightedCost`` to initialize the Sinkhorn OT loss.

Changes (2026-10-18):

- Per-point ``w_d`` is disabled (see ``_PER_POINT_DISABLED_MSG``). Use
  ``set_w_d_from_noise()`` for one noise-derived scalar weight per data dimension.
- The default ``w_d`` is now ``(34.38, 1, 34.38, 1)`` instead of ``1.0``, which removes
  the implicit phase weighting (see ``PHASE_IMPLICIT_WEIGHT``).
"""
import torch
import warnings
from typing import Optional, Union, List, Tuple

from .base import MT2DInverter
from .ot import _LOG_RHO_MIN, _LOG_RHO_MAX, _PHASE_NORM_DEG

_PER_POINT_DISABLED_MSG = (
    "Per-point w_d (shape (M, 4)) is disabled: per-point weights make the OT ground cost depend "
    "on the observation point, so it is no longer a Wasserstein distance between the two "
    "distributions and its physical meaning is unclear. Use set_w_d_from_noise() for one scalar "
    "weight per data dimension (rhoxy, phsxy, rhoyx, phsyx)."
)

# With w_d = 1, a 1-sigma phase residual costs (8 ln10 / pi)^2 ≈ 34.38 times a 1-sigma rho
# residual (relative impedance noise; cloud coordinates log10(rho)/8 and phi/90).
# The default w_d multiplies the rho weights by this factor so both cost the same per sigma.
# Phase keeps weight 1, so its balance against the (f, s) coordinates and blur is unchanged.
PHASE_IMPLICIT_WEIGHT = 34.38
DEFAULT_W_D = (PHASE_IMPLICIT_WEIGHT, 1.0, PHASE_IMPLICIT_WEIGHT, 1.0)


def make_weighted_cost_fn(
    w_s: float = 1.0,
    w_f: float = 1.0,
    w_d: Union[float, List[float], Tuple[float, ...], torch.Tensor] = 1.0,
):
    """
    Build weighted cost C_ij = w_s*(Δs)² + w_f*(Δlog f)² + sum_k w_d_k*(Δdata_k)².

    w_d supports:
        - scalar: same weight for all 4 data dims
        - sequence of 4: (rhoxy, phsxy, rhoyx, phsyx)
        - torch.Tensor of shape (4,): same as sequence of 4
    Per-point weights (shape (M, 4) or (4, M)) are disabled, see _PER_POINT_DISABLED_MSG.
    Per-dimension weights do not depend on the point, so C(x, y) = C(y, x)^T holds.
    """

    w_d_tensor: Optional[torch.Tensor] = None
    if torch.is_tensor(w_d):
        w_d_tensor = w_d
    elif isinstance(w_d, (list, tuple)):
        w_d_arr = tuple(float(x) for x in w_d)
        if len(w_d_arr) != 4:
            raise ValueError("w_d must be scalar, tensor, or sequence of length 4")
        w_d_tensor = torch.tensor(w_d_arr, dtype=torch.float64)
    else:
        w_d_arr = (float(w_d),) * 4
        w_d_tensor = torch.tensor(w_d_arr, dtype=torch.float64)

    # Detach to ensure no autograd tracking for weights.
    w_d_tensor = w_d_tensor.detach()

    _w_cache = {}

    def _coerce_w_d(w: torch.Tensor, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        """Return per-dimension weights with shape (1, 1, 1, 4) for broadcasting (cached)."""
        cache_key = (str(device), str(dtype), tuple(w.shape), int(w.ndim))
        cached = _w_cache.get(cache_key, None)
        if cached is not None:
            return cached

        w = w.to(device=device, dtype=dtype)
        if w.ndim != 1 or w.numel() != 4:
            raise ValueError(
                f"w_d tensor must be 1D with 4 elements, got shape {tuple(w.shape)}. {_PER_POINT_DISABLED_MSG}"
            )
        out = w.view(1, 1, 1, -1)
        _w_cache[cache_key] = out
        return out

    def cost_fn(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # x: (B, N, D), y: (B, M, D)
        B, N, D = x.shape
        M = y.shape[1]

        # (B, N, M)
        d_freq = (x[:, :, 0].unsqueeze(2) - y[:, :, 0].unsqueeze(1)).pow(2)
        d_stn = (x[:, :, 1].unsqueeze(2) - y[:, :, 1].unsqueeze(1)).pow(2)

        K = min(4, max(0, D - 2))
        if K == 0:
            d_data = torch.zeros((B, N, M), device=x.device, dtype=x.dtype)
        else:
            x_data = x[:, :, 2:2 + K].unsqueeze(2)      # (B, N, 1, K)
            y_data = y[:, :, 2:2 + K].unsqueeze(1)      # (B, 1, M, K)
            d = (x_data - y_data).pow(2)                # (B, N, M, K)
            w = _coerce_w_d(w_d_tensor, dtype=x.dtype, device=x.device)[..., :K]
            d_data = (d * w).sum(dim=-1)

        return (w_f * d_freq) + (w_s * d_stn) + d_data
    return cost_fn


class MT2DInverterWeightedCost(MT2DInverter):
    """
    MT2D inverter with weighted cost C_ij = w_s*(Δs)² + w_f*(Δlog f)² + sum_k w_d_k*(Δdata_k)².

    ot_options:
        w_s, w_f, w_d: weights (float or for w_d: length-4 list [w_rhoxy, w_phsxy, w_rhoyx, w_phsyx]).
        w_d defaults to DEFAULT_W_D; pass w_d=1.0 to get the previous (phase-weighted) cost.
    """

    def __init__(self, **kwargs):
        ot_options = kwargs.get("ot_options") or {}
        ot_options.setdefault("w_s", 1.0)
        ot_options.setdefault("w_f", 1.0)
        ot_options.setdefault("w_d", DEFAULT_W_D)
        kwargs["ot_options"] = ot_options
        super().__init__(**kwargs)

    def _init_sinkhorn(
        self,
        p: int,
        blur: float,
        scaling: float,
        reach: Optional[float],
        backend: str,
        w_s: float = 1.0,
        w_f: float = 1.0,
        w_d: Union[float, List[float], Tuple[float, ...], torch.Tensor] = DEFAULT_W_D,
        **kwargs,
    ):
        """Init Sinkhorn with custom weighted cost."""
        if w_s == "auto" or w_f == "auto" or w_d == "auto":
            raise ValueError(
                'w_s, w_f, w_d="auto" is deprecated. Provide explicit values, e.g. ot_options={"w_s": 1.0, "w_f": 1.0, "w_d": 1.0}'
            )
        w_d_norm = self._normalize_w_d(w_d)
        self._cost_weights = {"w_s": float(w_s), "w_f": float(w_f), "w_d": w_d_norm}
        cost_fn = make_weighted_cost_fn(w_s=float(w_s), w_f=float(w_f), w_d=w_d_norm)
        try:
            self.sinkhorn_loss = self.opt_config.create_sinkhorn_loss_with_cost(
                cost=cost_fn,
                blur=blur,
                scaling=scaling,
                reach=reach,
                debias=True,
                backend=backend
            )
            if torch.is_tensor(w_d_norm):
                w_d_desc = f"tensor{tuple(w_d_norm.shape)}@{w_d_norm.device.type}"
            else:
                w_d_desc = str(w_d_norm)
            print(
                f"✓ Sinkhorn OT Loss (weighted): w_s={w_s}, w_f={w_f}, w_d={w_d_desc}, "
                f"blur={blur:.4f}, scale={scaling}, reach={reach}"
            )
        except Exception as e:
            print(f"[Warning] Sinkhorn init failed: {e}")
            self.sinkhorn_loss = None

    def _normalize_w_d(
        self,
        w_d: Union[float, List[float], Tuple[float, ...], torch.Tensor],
    ) -> Union[Tuple[float, ...], torch.Tensor]:
        """Normalize w_d input.

        Returns:
            - tuple(4,) of floats for scalar/list/tuple
            - torch.Tensor of shape (4,) unchanged
        """
        if torch.is_tensor(w_d):
            if w_d.ndim != 1:
                raise ValueError(_PER_POINT_DISABLED_MSG)
            return w_d
        if isinstance(w_d, (list, tuple)):
            w = tuple(float(x) for x in w_d)
            if len(w) != 4:
                raise ValueError("w_d must be scalar, tensor, or sequence of length 4")
            return w
        return (float(w_d),) * 4

    def _prepare_6d_ot_cloud_obs(self, obs_dict):
        """6D observation point cloud; mask out NaN so OT receives only valid points."""
        valid_mask = self._get_6d_valid_mask()
        n_freq = len(self.freqs)
        n_stn = len(self.stations)
        log_f = torch.log10(self.freqs)
        norm_f = (log_f - log_f.min()) / (log_f.max() - log_f.min() + 1e-8)
        grid_f = norm_f.view(-1, 1).expand(n_freq, n_stn).flatten()[valid_mask]
        norm_s = (self.stations - self.stations.min()) / (self.stations.max() - self.stations.min() + 1e-8)
        grid_s = norm_s.view(1, -1).expand(n_freq, n_stn).flatten()[valid_mask]

        def _norm_obs(key: str, data: torch.Tensor):
            data_flat = data.flatten()[valid_mask]
            if "rho" in key.lower():
                val_log = torch.log10(data_flat + 1e-12)
                return (val_log - _LOG_RHO_MIN) / (_LOG_RHO_MAX - _LOG_RHO_MIN)
            return data_flat / _PHASE_NORM_DEG

        obs_rhoxy = _norm_obs("rhoxy", obs_dict["rhoxy"])
        obs_phsxy = _norm_obs("phsxy", obs_dict["phsxy"])
        obs_rhoyx = _norm_obs("rhoyx", obs_dict["rhoyx"])
        obs_phsyx = _norm_obs("phsyx", obs_dict["phsyx"])
        obs_points = torch.stack([grid_f, grid_s, obs_rhoxy, obs_phsxy, obs_rhoyx, obs_phsyx], dim=1)
        return obs_points.unsqueeze(0)

    def _prepare_6d_ot_cloud_pred(self, pred_dict):
        """6D prediction point cloud; use same mask as obs for matching."""
        valid_mask = self._get_6d_valid_mask()
        n_freq = len(self.freqs)
        n_stn = len(self.stations)
        log_f = torch.log10(self.freqs)
        norm_f = (log_f - log_f.min()) / (log_f.max() - log_f.min() + 1e-8)
        grid_f = norm_f.view(-1, 1).expand(n_freq, n_stn).flatten()[valid_mask]
        norm_s = (self.stations - self.stations.min()) / (self.stations.max() - self.stations.min() + 1e-8)
        grid_s = norm_s.view(1, -1).expand(n_freq, n_stn).flatten()[valid_mask]

        def _norm_pred(key: str, data: torch.Tensor):
            data_flat = data.flatten()[valid_mask]
            if "rho" in key.lower():
                val_log = torch.log10(data_flat + 1e-12)
                return (val_log - _LOG_RHO_MIN) / (_LOG_RHO_MAX - _LOG_RHO_MIN)
            return data_flat / _PHASE_NORM_DEG

        pred_rhoxy = _norm_pred("rhoxy", pred_dict["rhoxy"])
        pred_phsxy = _norm_pred("phsxy", pred_dict["phsxy"])
        pred_rhoyx = _norm_pred("rhoyx", pred_dict["rhoyx"])
        pred_phsyx = _norm_pred("phsyx", pred_dict["phsyx"])
        pred_points = torch.stack([grid_f, grid_s, pred_rhoxy, pred_phsxy, pred_rhoyx, pred_phsyx], dim=1)
        return pred_points.unsqueeze(0)

    def _prepare_6d_ot_cloud(self, pred_dict, obs_dict):
        return self._prepare_6d_ot_cloud_pred(pred_dict), self._prepare_6d_ot_cloud_obs(obs_dict)


    def compute_w_d_per_point_from_noise(self, *args, **kwargs):
        raise NotImplementedError(_PER_POINT_DISABLED_MSG)

    def update_ot_w_d_per_point_from_noise(self, *args, **kwargs):
        raise NotImplementedError(_PER_POINT_DISABLED_MSG)

    def compute_w_d_from_noise(self, ref_key: str = "rhoxy") -> Tuple[float, float, float, float]:
        """Per-dimension scalar w_d that puts rho and phase on the same noise scale.

        w_k = (sigma_ref / sigma_k)^2, where sigma_k is the median effective noise std of
        component k in point-cloud units (noise-floor clipped, NaN points excluded) and
        sigma_ref is that of ``ref_key`` (so w_d[ref_key] = 1). A 1-sigma residual then costs
        the same in every data dimension, so rho and phase steer the gradient direction with
        equal weight per sigma. Only one scalar per dimension: no per-frequency/per-point split.

        For relative impedance noise above the floors the result is
        (1, (pi / (8 ln 10))^2, 1, (pi / (8 ln 10))^2) ≈ (1, 0.029, 1, 0.029),
        independent of the noise level.
        """
        keys = ("rhoxy", "phsxy", "rhoyx", "phsyx")
        med = {}
        for k in keys:
            s = self.get_effective_cloud_noise_std(k)
            if s is None:
                raise RuntimeError(f"Missing data_noise_std[{k!r}]. Call create_synthetic_data/load_obs_data first.")
            valid = ~torch.isnan(self.obs_data[k])
            med[k] = float(torch.median(s[valid]))
        ref = med[ref_key]
        return tuple((ref / med[k]) ** 2 for k in keys)

    def set_w_d_from_noise(
        self,
        ref_key: str = "rhoxy",
        w_d_scale: Union[float, List[float], Tuple[float, ...]] = 1.0,
    ) -> Tuple[float, float, float, float]:
        """Set ot_config['w_d'] = compute_w_d_from_noise() * w_d_scale and re-init Sinkhorn.

        ``w_d_scale`` (scalar or length 4, [rhoxy, phsxy, rhoyx, phsyx]) is an optional manual
        multiplier applied on top, e.g. to emphasise one mode.
        """
        w = self.compute_w_d_from_noise(ref_key=ref_key)
        scale = [float(x) for x in w_d_scale] if isinstance(w_d_scale, (list, tuple)) else [float(w_d_scale)] * 4
        if len(scale) != 4:
            raise ValueError("w_d_scale must be scalar or length-4")
        w_d = tuple(wi * si for wi, si in zip(w, scale))
        self.ot_config["w_d"] = w_d
        self._init_sinkhorn(**self.ot_config)
        print(f"✓ w_d from noise (ref={ref_key}): " + ", ".join(f"{x:.4g}" for x in w_d))
        return w_d

    def print_ot_dimension_contributions(self, mode: str = "6dot"):
        """Print per-dimension contributions for OT diagnostic.

        Shows E[(Δx_k)²] (raw) and weighted contribution w_k*E[(Δx_k)²] when using
        WeightedCost, so the sum reflects the actual cost under same-(f,s) matching.
        """
        last_mode = getattr(self, "_last_inversion_mode", None)
        if last_mode == "mse":
            warnings.warn(
                "Last inversion used mode='mse' (no OT loss). "
                "OT dimension contributions shown here are for diagnostic only, "
                "they do not reflect the actual minimized misfit.",
                UserWarning,
                stacklevel=2,
            )
        if self.forward_operator is None or self.model_log_sigma is None:
            print("Call set_forward_operator and initialize_model first.")
            return
        with torch.no_grad():
            sigma_full = self._assemble_sigma_full(torch.exp(self.model_log_sigma))
            pred_dict = self.forward_operator(sigma_full)
        obs_dict = self.obs_data

        if mode == "6dot":
            cloud_pred, cloud_obs = self._prepare_6d_ot_cloud(pred_dict, obs_dict)
            dim_names = ["freq(norm)", "station(norm)", "rhoxy", "phsxy", "rhoyx", "phsyx"]
        else:
            key = list(obs_dict.keys())[0]
            cloud_pred = self._prepare_3d_ot_cloud(pred_dict[key], key)
            cloud_obs = self._prepare_3d_ot_cloud(obs_dict[key], key)
            dim_names = ["freq(norm)", "station(norm)", "value(norm)"]

        pred = cloud_pred.squeeze(0)
        obs = cloud_obs.squeeze(0)
        n_dim = pred.shape[1]

        # Get cost weights for weighted contribution (WeightedCost only)
        cw = getattr(self, "_cost_weights", None)
        w_vec = None
        if cw is not None and mode == "6dot":
            w_s, w_f = float(cw.get("w_s", 1.0)), float(cw.get("w_f", 1.0))
            w_d = cw.get("w_d")
            if isinstance(w_d, (list, tuple)) and len(w_d) == 4:
                w_vec = [w_f, w_s] + [float(x) for x in w_d]
            elif isinstance(w_d, (int, float)):
                w_vec = [w_f, w_s] + [float(w_d)] * 4
            elif hasattr(w_d, "mean"):  # per-point tensor: use mean per dim
                w_d_arr = w_d.mean(dim=0).cpu().numpy() if w_d.dim() == 2 else [float(w_d.mean())] * 4
                w_vec = [w_f, w_s] + [float(x) for x in w_d_arr[:4]]
            else:
                w_vec = [w_f, w_s, 1.0, 1.0, 1.0, 1.0]

        print("\n" + "=" * 86)
        print("OT dimension contributions (same-(f,s) matching)")
        print("-" * 86)
        if w_vec is not None:
            print(f"{'dim':<3} {'name':<16} {'E[(Δx_k)^2]':>16} {'w_k':>10} {'w_k*E':>16}")
        else:
            print(f"{'dim':<3} {'name':<16} {'E[(Δx_k)^2]':>16}")
        print("-" * 86)
        total_raw = 0.0
        total_weighted = 0.0
        for k in range(n_dim):
            delta_sq = ((pred[:, k] - obs[:, k]) ** 2).mean().item()
            total_raw += delta_sq
            w_k = float(w_vec[k]) if w_vec is not None and k < len(w_vec) else 1.0
            contrib = w_k * delta_sq
            total_weighted += contrib
            pred_min, pred_max = pred[:, k].min().item(), pred[:, k].max().item()
            obs_min, obs_max = obs[:, k].min().item(), obs[:, k].max().item()
            if w_vec is not None:
                print(f"{k:<3} {dim_names[k]:<16} {delta_sq:>16.6e} {w_k:>10.4f} {contrib:>16.6e}")
            else:
                print(f"{k:<3} {dim_names[k]:<16} {delta_sq:>16.6e}")
            print(f"    range pred=[{pred_min:.4f}, {pred_max:.4f}]  obs=[{obs_min:.4f}, {obs_max:.4f}]")
        print("-" * 86)
        print(f"  Sum E[(Δx_k)²] (raw)     = {total_raw:.6e}")
        if w_vec is not None:
            print(f"  Sum w_k*E[(Δx_k)²] (cost) = {total_weighted:.6e}")
        st_min = self.stations.min().item()
        st_max = self.stations.max().item()
        L_s = st_max - st_min if st_max > st_min else 1.0
        log_f = torch.log10(self.freqs)
        L_f = (log_f.max() - log_f.min()).item() if log_f.numel() > 1 else 1.0
        station_in_01 = 0 <= pred[:, 1].min().item() <= pred[:, 1].max().item() <= 1
        print(f"\n  [Check] station normalized to [0,1]: {station_in_01}")
        print(f"  Physical scales: L_s={L_s/1e3:.4f} km, L_f={L_f:.4f}")
        print("=" * 86 + "\n")
