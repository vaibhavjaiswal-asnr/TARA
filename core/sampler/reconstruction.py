"""Validate the recorded inputs to deterministic vibrational sampling."""

import numpy as np

from core.config import VibrationSamplingConfig
from core.data.spectra_ensemble import SamplingBlock


def _validate_reconstruction_domains(boundaries, energy_grid, spatial_method):
    """Validate recorded energy domains without changing their order.

    Parameters
    ----------
    boundaries : numpy.ndarray
        Domain pairs in eV, with shape (n_domains, 2).
    energy_grid : numpy.ndarray
        Standardized reference grid in eV.
    spatial_method : str
        Canonical name of the spatial operator.

    Raises
    ------
    ValueError
        If domain bounds are invalid for the selected operator.
    """
    SamplingBlock._validate_boundaries(boundaries)
    if np.any(boundaries[:, 0] < 0):
        raise ValueError("Domain boundaries cannot start below zero eV.")

    # The spatial operators allow overlaps within two mean grid steps.
    # Inspect sorted intervals without changing the order of the stored state.
    ordered = boundaries[np.argsort(boundaries[:, 0], kind="stable")]
    if spatial_method == "crossfade":
        ordered = ordered[
            (ordered[:, 1] > energy_grid[0]) & (ordered[:, 0] < energy_grid[-1])
        ]
        ordered = np.clip(ordered, energy_grid[0], energy_grid[-1])
    tolerance = 2.0 * abs(float(np.mean(np.diff(energy_grid))))
    if np.any(ordered[:-1, 1] > ordered[1:, 0] + tolerance):
        raise ValueError("Domain boundaries overlap beyond the spatial operator tolerance.")


def _multiplier_matrix(values, name, upper_bound, n_domains, compact, rank, *, physical):
    """Validate one parameter array and convert it to multiplier rows.

    Parameters
    ----------
    values : array_like or None
        A single row or a matrix of parameters.
    name : str
        Public parameter name for diagnostics.
    upper_bound : float
        Configured physical bound, or one for dimensionless multipliers.
    n_domains : int
        Number of columns after expansion.
    compact : bool
        Whether a one-column array can represent every domain.
    rank : int
        Required input rank before returning a matrix.
    physical : bool
        Whether the array contains physical shifts.

    Returns
    -------
    numpy.ndarray or None
        Full-domain multiplier matrix, using a broadcast view where possible.
    """
    if values is None:
        return None
    state = np.asarray(values)
    if np.iscomplexobj(state):
        raise ValueError(f"{name} must contain real values.")
    state = state.astype(np.float64, copy=False)
    if state.ndim != rank:
        raise ValueError(f"{name} must be a {rank}-dimensional array.")
    state = np.atleast_2d(state)
    if not state.shape[0]:
        raise ValueError(f"{name} must contain at least one sample.")
    if state.shape[1] != n_domains and not (compact and state.shape[1] == 1):
        raise ValueError(f"{name} has an invalid domain count for the correlation layout.")
    if not np.all(np.isfinite(state)):
        raise ValueError(f"{name} must contain only finite values.")
    if upper_bound == 0:
        if np.any(state != 0):
            raise ValueError(f"{name} must be zero when its configured bound is zero.")
    elif physical:
        if np.any(np.abs(state) > upper_bound):
            raise ValueError(f"{name} must remain inside its configured physical bounds.")
        state = state / upper_bound
    SamplingBlock._validate_state_array(state, len(state), n_domains, name)
    return np.broadcast_to(state, (len(state), n_domains))


def _required_state(state, bound, template, name):
    """Supply zero multipliers only for an omitted, disabled perturbation.

    Parameters
    ----------
    state : numpy.ndarray or None
        Provided multiplier rows.
    bound : float
        Configured physical bound.
    template : numpy.ndarray
        Shape of the other perturbation group.
    name : str
        Argument name for a missing enabled group.

    Returns
    -------
    numpy.ndarray
        Validated multiplier rows or a broadcast zero matrix.
    """
    if state is not None:
        return state
    if bound > 0.0:
        raise ValueError(f"{name} is required for an enabled perturbation.")
    return np.broadcast_to(0.0, template.shape)


def _reconstruction_multipliers(
    config: VibrationSamplingConfig, n_domains: int, mode: str, rank: int,
    spatial_multipliers, amplitude_multipliers, energy_shift_mev, amplitude_shift_pct,
):
    """Resolve the public parameter representations to validated multiplier rows.

    Parameters
    ----------
    config : VibrationSamplingConfig
        Bounds, domain correlation, and stochastic coupling settings.
    n_domains : int
        Number of supplied energy domains.
    mode : {"stochastic", "preview"}
        Numerical evaluation mode.
    rank : int
        Required rank of each supplied perturbation array.
    spatial_multipliers, amplitude_multipliers : array_like or None
        Dimensionless perturbation state.
    energy_shift_mev, amplitude_shift_pct : array_like or None
        Alternative physical perturbations in meV and percent.

    Returns
    -------
    tuple of numpy.ndarray or None
        Full-domain spatial and amplitude state. A missing amplitude matrix
        identifies a shared stochastic multiplier.
    """
    physical = energy_shift_mev is not None or amplitude_shift_pct is not None
    multipliers = spatial_multipliers is not None or amplitude_multipliers is not None
    if physical == multipliers:
        raise ValueError("Supply exactly one representation: multipliers or physical shifts.")

    energy_bound = config.max_energy_shift_mev
    amplitude_bound = config.max_amplitude_shift_pct
    compact = config.correlation_strategy == "random_group"
    coupled = mode == "stochastic" and config.variable_coupling == "coupled"
    spatial_name = "energy_shift_mev" if physical else "spatial_multipliers"
    amplitude_name = "amplitude_shift_pct" if physical else "amplitude_multipliers"
    spatial = _multiplier_matrix(
        energy_shift_mev if physical else spatial_multipliers,
        spatial_name, energy_bound if physical else 1.0, n_domains, compact, rank,
        physical=physical,
    )
    amplitude = _multiplier_matrix(
        amplitude_shift_pct if physical else amplitude_multipliers,
        amplitude_name, amplitude_bound if physical else 1.0, n_domains, compact, rank,
        physical=physical,
    )
    if coupled and not physical:
        if spatial is None or amplitude is not None:
            raise ValueError(
                "Coupled stochastic replay requires spatial_multipliers "
                "with amplitude_multipliers=None."
            )
        return spatial, None

    spatial = _required_state(spatial, energy_bound, amplitude, spatial_name)
    amplitude = _required_state(amplitude, amplitude_bound, spatial, amplitude_name)
    if spatial.shape != amplitude.shape:
        raise ValueError(f"{spatial_name} and {amplitude_name} row counts must match.")
    if coupled and energy_bound > 0 and amplitude_bound > 0:
        # Physical records have rounded products, even when they share one state.
        if not np.allclose(spatial, amplitude, rtol=0.0, atol=1e-12):
            raise ValueError("Coupled physical shifts must represent the same multipliers.")
    return spatial, amplitude
