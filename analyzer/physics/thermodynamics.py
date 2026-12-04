from collections.abc import Sequence

import numpy as np
from numba import njit, prange
from scipy.constants import physical_constants, hbar, m_u, eV, angstrom

from common.validation import require_finite_nonnegative, require_finite_positive

# ==============================================================================
#  MODULE CONSTANTS
# ==============================================================================

# Extract Boltzmann constant in eV/K at module level so Numba can use it as a 
# compile-time constant. (Numba cannot access dictionary lookups inside JIT).
KB_EV = physical_constants["Boltzmann constant in eV/K"][0]

# Dynamically calculate the MSD conversion factor: (hbar^2) / (amu * eV)
# This yields m^2. We divide by (angstrom^2) to convert to physical Angstroms^2.
HBAR2_AMU_EV_ANGSTROM2 = (hbar**2) / (m_u * eV * (angstrom**2))

# ==============================================================================
#  NUMBA KERNELS (Thermodynamics)
# ==============================================================================

def _with_debye_tail(
    pdos: np.ndarray, E: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Extend a positive-origin VDOS to zero for thermodynamic integration.

    Parameters
    ----------
    pdos : numpy.ndarray
        One-dimensional VDOS sampled at E.
    E : numpy.ndarray
        Matching one-dimensional energy grid in eV, assumed to be strictly
        increasing and nonnegative.

    Returns
    -------
    pdos, E : tuple of numpy.ndarray
        Original arrays for a zero-origin grid, or extended arrays in the
        same order. The tabulated spectrum retains its original scale.

    Raises
    ------
    ValueError
        If the arrays are empty or incompatible, or the first energy is
        negative or nonfinite.

    Notes
    -----
    The low-energy continuation is quadratic and anchored at the first
    tabulated density. Use the same 2,000 interior points as Core.
    """
    if E.ndim != 1 or pdos.shape != E.shape or E.size == 0:
        raise ValueError("E and pdos must be matching nonempty 1-D arrays.")

    first_energy = E[0]
    if not np.isfinite(first_energy) or first_energy < 0.0:
        raise ValueError("The first energy must be finite and nonnegative.")
    if first_energy == 0.0:
        return pdos, E

    # The tabulated spectrum already contains the join point.
    tail_energy = np.linspace(0.0, first_energy, num=2002)[:-1]
    tail_pdos = pdos[0] * (tail_energy / first_energy) ** 2
    return np.concatenate((tail_pdos, pdos)), np.concatenate((tail_energy, E))


@njit(cache=True)
def calc_cv_numba(pdos: np.ndarray, E: np.ndarray, T: float) -> float:
    """
    Calculates the Heat Capacity (Cv) at constant volume using Numba optimization.

    Formula:
        Cv(T) = integral( (E/kT)^2 * exp(E/kT) / (exp(E/kT) - 1)^2 * DOS(E) ) dE

    Parameters
    ----------
    pdos : np.ndarray
        The Partial Density of States (PDOS) density values.
    E : np.ndarray
        The energy grid corresponding to the PDOS (in eV).
    T : float
        Temperature in Kelvin.

    Returns
    -------
    float
        The calculated Heat Capacity (Cv) in [eV/K].
    """
    # 1. Handle T=0 Limit (Ground State)
    if T <= 1e-6:
        return 0.0

    # 2. Compute the integrand (Vectorized)
    # beta = E / (kB * T)
    beta = E / (KB_EV * T)
    
    # Initialize kernel array
    kernel = np.empty_like(beta)

    # 3. Safe Loop for Kernel Calculation
    # We iterate manually to handle numerical singularities robustly
    for i in range(len(beta)):
        b = beta[i]
        
        # Limit check: x^2 * e^x / (e^x - 1)^2 as x->0 equals 1.0
        if b < 1e-6:
            kernel[i] = 1.0
            
        # Overflow check: e^x / (e^x)^2 = e^-x. For large x, this vanishes.
        elif b > 500:
            kernel[i] = 0.0
            
        else:
            ex = np.exp(b)
            denom = (ex - 1.0)
            # Standard Formula
            kernel[i] = (b * b) * ex / (denom * denom)

    # Integrate over the actual phonon energy grid.
    y = pdos * kernel
    return np.trapezoid(y, E)


@njit(cache=True)
def calc_entropy_numba(pdos: np.ndarray, E: np.ndarray, T: float) -> float:
    """
    Calculates the Vibrational Entropy (S) using Numba optimization.

    Formula:
        S(T) = kB * integral( [ beta / (exp(beta)-1) - ln(1 - exp(-beta)) ] * DOS(E) ) dE
        where beta = E / (kB * T)

    Parameters
    ----------
    pdos : np.ndarray
        The Partial Density of States (PDOS) density values.
    E : np.ndarray
        The energy grid corresponding to the PDOS (in eV).
    T : float
        Temperature in Kelvin.

    Returns
    -------
    float
        The calculated Entropy in [eV/K].
    """
    # 1. Handle T=0 Limit
    if T <= 1e-6:
        return 0.0

    beta = E / (KB_EV * T)
    kernel = np.empty_like(beta)

    # 2. Safe Loop for Kernel Calculation
    for i in range(len(beta)):
        b = beta[i]
        
        if b < 1e-6:
            # As E->0, beta->0. The term -ln(1-exp(-b)) diverges.
            # However, physical PDOS(E) ~ E^2 for crystals, so PDOS(0)=0.
            # We set kernel to 0.0 to rely on PDOS killing the divergence.
            kernel[i] = 0.0 
            
        elif b > 500:
            # Large beta limit: S -> 0
            kernel[i] = 0.0
            
        else:
            ex = np.exp(b)
            # S = kB * ( term1 + term2 )
            term1 = b / (ex - 1.0)
            term2 = -np.log(1.0 - np.exp(-b))
            kernel[i] = term1 + term2

    # 3. Integrate
    y = pdos * kernel
    return KB_EV * np.trapezoid(y, E)

@njit(cache=True)
def calc_phonon_moment_numba(pdos: np.ndarray, E: np.ndarray, n: int) -> float:
    """
    Calculates the n-th spectral moment of the phonon density of states.

    Formula:
        mu_n = integral( E^n * DOS(E) ) dE

    Parameters
    ----------
    pdos : np.ndarray
        The Partial Density of States (PDOS) density values.
    E : np.ndarray
        The energy grid corresponding to the PDOS (in eV).
    n : int
        The order of the moment (e.g., 1, 2, -1, -2).

    Returns
    -------
    float
        The value of the calculated moment.
    """
    # 1. Create the integrand term E^n
    if n == 0:
        term = np.ones_like(E)
    elif n == 1:
        term = E
    elif n == 2:
        term = E * E
    else:
        # Generic case with singularity protection
        term = np.empty_like(E)
        for i in range(len(E)):
            val = E[i]
            # Handle singularity for negative moments at E=0
            if val < 1e-12 and n < 0:
                 term[i] = 0.0 
            else:
                 term[i] = val ** n
    
    # 2. Integrate
    y = pdos * term
    return np.trapezoid(y, E)

@njit(cache=True)
def calc_zero_point_energy_numba(pdos: np.ndarray, E: np.ndarray) -> float:
    """
    Calculates the Zero Point Energy (ZPE) using Numba optimization.

    Formula:
        E_zpe = 0.5 * integral( E * DOS(E) ) dE

    Parameters
    ----------
    pdos : np.ndarray
        The Partial Density of States (PDOS) density values.
    E : np.ndarray
        The energy grid corresponding to the PDOS (in eV).

    Returns
    -------
    float
        The calculated Zero Point Energy in [eV].
    """
    # Use the 1st moment (n=1) to calculate the integral of E * DOS(E)
    mu_1 = calc_phonon_moment_numba(pdos, E, 1)
    return 0.5 * mu_1


@njit(cache=True)
def calc_free_energy_numba(pdos: np.ndarray, E: np.ndarray, T: float) -> float:
    """
    Calculates the Helmholtz Free Energy (F) using Numba optimization.

    Formula:
        F(T) = U - TS
             = kB * T * integral( ln(2 * sinh(beta/2)) * DOS(E) ) dE
             = ZPE + kB * T * integral( ln(1 - exp(-beta)) * DOS(E) ) dE

    Parameters
    ----------
    pdos : np.ndarray
        The Partial Density of States (PDOS) density values.
    E : np.ndarray
        The energy grid corresponding to the PDOS (in eV).
    T : float
        Temperature in Kelvin.

    Returns
    -------
    float
        The calculated Free Energy in [eV].
    """
    # 1. Calculate Zero Point Energy:
    zpe = calc_zero_point_energy_numba(pdos, E)

    # 2. Handle T=0 Limit (Zero Point Energy)
    if T <= 1e-6:
        return zpe

    beta = E / (KB_EV * T)
    kernel = np.empty_like(beta)

    # 3. Safe Loop for Kernel Calculation
    for i in range(len(beta)):
        b = beta[i]
        
        if b < 1e-9:
            # Limit E->0
            kernel[i] = 0.0
            
        else:
            # F_thermal kernel: ln(1 - e^-beta)
            kernel[i] = np.log(1.0 - np.exp(-b))

    # 4. Combine ZPE with the thermal integral
    y = pdos * kernel
    thermal_contribution = (KB_EV * T) * np.trapezoid(y, E)

    # 5. Return the total Free Energy
    return zpe + thermal_contribution

@njit(cache=True)
def calc_internal_energy_numba(pdos: np.ndarray, E: np.ndarray, T: float) -> float:
    """
    Calculates the Internal Energy (U) using Numba optimization.

    Formula:
        U(T) = integral( E * (occupancy + 0.5) * DOS(E) ) dE
             = ZPE + integral( E * occupancy * DOS(E) ) dE
        occupancy = 1 / (exp(E/kT) - 1)

    Parameters
    ----------
    pdos : np.ndarray
        The Partial Density of States (PDOS) density values.
    E : np.ndarray
        The energy grid corresponding to the PDOS (in eV).
    T : float
        Temperature in Kelvin.

    Returns
    -------
    float
        The calculated Internal Energy in [eV].
    """
    # 1. Calculate Zero Point Energy
    zpe = calc_zero_point_energy_numba(pdos, E)

    # 2. Handle T=0 Limit (Zero Point Energy)
    if T <= 1e-6:
        return zpe

    beta = E / (KB_EV * T)
    kernel = np.empty_like(beta)

    # 3. Safe Loop for Kernel Calculation
    for i in range(len(beta)):
        b = beta[i]
        if b < 1e-6:
            # E * occupancy -> kT as E -> 0
            kernel[i] = (KB_EV * T)
            
        elif b > 500:
            kernel[i] = 0.0
            
        else:
            # U_thermal kernel: E / (e^beta - 1)
            occupancy = 1.0 / (np.exp(b) - 1.0)
            kernel[i] = E[i] * occupancy

    # 4. Calculate the thermal integral
    y = pdos * kernel
    thermal_contribution = np.trapezoid(y, E)

    # 5. Return the total Internal Energy
    return zpe + thermal_contribution

@njit(cache=True)
def calc_log_moment_numba(pdos: np.ndarray, E: np.ndarray) -> float:
    """
    Calculates the logarithmic moment of the phonon density of states.
    Formula:
        mu_log = exp( integral( ln(E) * DOS(E) ) dE / integral( DOS(E) ) dE )

    Parameters
    ----------
    pdos : np.ndarray
        The Partial Density of States (PDOS) density values.
    E : np.ndarray
        The energy grid corresponding to the PDOS (in eV).

    Returns
    -------
    float
        The calculated logarithmic moment.
    """
    # Normalize area to ensure consistent probability distribution
    area = np.trapezoid(pdos, E)
    if area == 0:
        return 0.0
        
    # Mask out values near E=0 to avoid taking the log of zero or negative numbers
    mask = E > 1e-12
    e_valid = E[mask]
    pdos_valid = pdos[mask]
    
    norm_pdos = pdos_valid / area
    ln_e = np.log(e_valid)
    
    # Integrate on the actual coordinate axis rather than assuming equally spaced samples.
    return np.exp(np.trapezoid(norm_pdos * ln_e, e_valid))


@njit(cache=True)
def calc_teff_numba(pdos: np.ndarray, E: np.ndarray, T: float) -> float:
    """
    Calculates the Effective Temperature (T_eff) using Numba optimization.

    Formula:
        T_eff = 1/k_B * integral( E * (occupancy + 0.5) * DOS(E) ) dE
        (This is equivalent to the internal energy per DoF divided by k_B)

    Parameters
    ----------
    pdos : np.ndarray
        The Partial Density of States (PDOS) density values.
    E : np.ndarray
        The energy grid corresponding to the PDOS (in eV).
    T : float
        Temperature in Kelvin.

    Returns
    -------
    float
        The calculated Effective Temperature in [K].
    """
    if T <= 1e-6:
        # Zero-point motion limit
        kernel = 0.5 * E / KB_EV
        return float(np.trapezoid(kernel * pdos, E))

    beta = E / (KB_EV * T)
    kernel = np.empty_like(beta)

    for i in range(len(beta)):
        b = beta[i]
        if b < 1e-6:
            # E * (kT/E) / kB = T
            kernel[i] = T
        elif b > 500:
            kernel[i] = (E[i] * 0.5) / KB_EV
        else:
            occupancy = 1.0 / (np.exp(b) - 1.0)
            kernel[i] = (E[i] * (occupancy + 0.5)) / KB_EV

    return float(np.trapezoid(kernel * pdos, E))


@njit(cache=True)
def calc_msd_numba(pdos: np.ndarray, E: np.ndarray, T: float, mass_amu: float = 1.0) -> float:
    """
    Calculates the Mean Square Displacement (MSD) in Angstroms^2.
    
    Formula:
        MSD = (hbar^2 / mass) * integral( (1/E) * (occupancy + 0.5) * DOS(E) ) dE

    Parameters
    ----------
    pdos : np.ndarray
        The Partial Density of States (PDOS) density values.
    E : np.ndarray
        The energy grid corresponding to the PDOS (in eV).
    T : float
        Temperature in Kelvin.
    mass_amu : float
        The atomic mass of the element in AMU (e.g., 1.008 for H, 12.011 for C).

    Returns
    -------
    float
        The calculated Mean Square Displacement in [Angstroms^2].
    """
    integrand = np.empty_like(E)

    if T <= 1e-6:
        # Ground State Limit (Zero Point Displacement)
        for i in range(len(E)):
            if E[i] < 1e-8:
                integrand[i] = 0.0 # g(E)/E goes to 0 as E->0
            else:
                integrand[i] = (0.5 / E[i]) * pdos[i]
    else:
        # Thermal Limit
        beta = E / (KB_EV * T)
        for i in range(len(beta)):
            b = beta[i]
            if E[i] < 1e-8:
                # CRITICAL: L'Hopital's analytical limit for 0/0 acoustic tail.
                # Integrand ~ (1/E) * (kT/E) * (A * E^2) = A * kT
                # We find the Debye coefficient 'A' from the next bin.
                if i + 1 < len(E) and E[i+1] > 1e-8:
                    A = pdos[i+1] / (E[i+1]**2)
                    integrand[i] = A * (KB_EV * T)
                else:
                    integrand[i] = 0.0
            elif b > 500:
                integrand[i] = (0.5 / E[i]) * pdos[i]
            else:
                occupancy = 1.0 / (np.exp(b) - 1.0)
                integrand[i] = ((occupancy + 0.5) / E[i]) * pdos[i]

    integral = np.trapezoid(integrand, E)
    
    # Apply the quantum mass-scaling factor
    return float((HBAR2_AMU_EV_ANGSTROM2 / mass_amu) * integral)


# Moment and integral indices shared by weight preparation and result assembly.
(
    _M_MINUS_2, _M_MINUS_1, _M_1, _M_2, _LOG, _AREA,
    _CV, _ENTROPY, _THERMAL_ENERGY, _MSD, _FREE, _TEFF,
) = range(12)

_PROPERTY_INTEGRALS = {
    "zero_point_energy": (_M_1,),
    "moment_-2": (_M_MINUS_2,),
    "moment_-1": (_M_MINUS_1,),
    "moment_1": (_M_1,),
    "moment_2": (_M_2,),
    "log_moment": (_LOG, _AREA),
    "cv": (_CV,),
    "entropy": (_ENTROPY,),
    "internal_energy": (_THERMAL_ENERGY, _M_1),
    "msd": (_MSD,),
    "free_energy": (_FREE, _M_1),
    "teff": (_TEFF,),
}

DEFAULT_THERMODYNAMIC_PROPERTIES = (
    "zero_point_energy", "moment_-2", "moment_-1", "moment_1", "moment_2",
    "log_moment", "cv", "entropy", "internal_energy", "msd",
)


@njit(cache=True)
def _thermal_integrand(code, energy, beta, kt, exp_beta, temperature_k):
    """Evaluate one temperature-dependent integrand at a grid point.

    Parameters
    ----------
    code : int
        Index of the thermal integral to evaluate.
    energy : float
        Energy in eV.
    beta : float
        Energy divided by kT, or infinity in the ground-state limit.
    kt : float
        Boltzmann constant times temperature in eV, or zero in the
        ground-state limit.
    exp_beta : float
        Exponential of beta when needed by the scalar kernels.
    temperature_k : float
        Calculation temperature in kelvin.

    Returns
    -------
    float
        Energy-dependent multiplier of the density at this point.
    """
    if code == _MSD:
        if energy < 1e-8:
            # Preparation assigns any acoustic-limit contribution to the next bin.
            return 0.0
        if beta > 500.0:
            return 0.5 / energy
        return (1.0 / (exp_beta - 1.0) + 0.5) / energy
    if code == _TEFF:
        if beta < 1e-6:
            return temperature_k
        if beta > 500.0:
            return 0.5 * energy / KB_EV
        return energy * (1.0 / (exp_beta - 1.0) + 0.5) / KB_EV
    if kt == 0.0 or beta > 500.0:
        return 0.0
    if code == _FREE:
        return 0.0 if beta < 1e-9 else np.log(1.0 - np.exp(-beta))
    if beta < 1e-6:
        if code == _CV:
            return 1.0
        if code == _THERMAL_ENERGY:
            return kt
        return 0.0
    denom = exp_beta - 1.0
    if code == _CV:
        return beta * beta * exp_beta / (denom * denom)
    if code == _ENTROPY:
        return beta / denom - np.log(1.0 - np.exp(-beta))
    return energy * (1.0 / denom)


@njit(cache=True)
def _thermodynamic_integrands(energy_grid, terms, temperature_k):
    """Tabulate the selected integrands with the scalar kernels' cutoffs.

    Parameters
    ----------
    energy_grid : numpy.ndarray
        Energy grid in eV, including any Debye continuation.
    terms : numpy.ndarray
        Integral indices in the order to evaluate.
    temperature_k : float
        Calculation temperature in kelvin.

    Returns
    -------
    numpy.ndarray
        Density multipliers with shape (n_energy, n_terms).
    """
    integrands = np.empty((len(energy_grid), len(terms)))
    kt = KB_EV * temperature_k if temperature_k > 1e-6 else 0.0
    thermal = kt > 0.0 and np.any(terms >= _CV)
    for i, energy in enumerate(energy_grid):
        beta = energy / kt if thermal else np.inf
        exp_beta = np.exp(beta) if beta <= 500.0 else 0.0
        for j, code in enumerate(terms):
            if code == _M_MINUS_2:
                value = 0.0 if energy < 1e-12 else energy ** -2
            elif code == _M_MINUS_1:
                value = 0.0 if energy < 1e-12 else energy ** -1
            elif code == _M_1:
                value = energy
            elif code == _M_2:
                value = energy * energy
            elif code == _LOG:
                value = np.log(energy) if energy > 1e-12 else 0.0
            elif code == _AREA:
                value = 1.0
            else:
                value = _thermal_integrand(code, energy, beta, kt, exp_beta, temperature_k)
            integrands[i, j] = value
    return integrands


def _thermodynamic_weights(grid, terms, temperature_k):
    """Prepare trapezoidal coefficients for all physical spectrum lengths.

    Parameters
    ----------
    grid : numpy.ndarray
        Shared physical energy coordinates in eV.
    terms : tuple of int
        Requested integral indices.
    temperature_k : float
        Calculation temperature in kelvin.

    Returns
    -------
    weights, endpoints : tuple of numpy.ndarray
        Per-point weights and weights for the last point of a physical row.
        Both arrays have shape (n_energy, n_terms).
    """
    tail_basis, energy = _with_debye_tail(np.ones_like(grid), grid)
    tail_size = energy.size - grid.size
    integrands = _thermodynamic_integrands(energy, np.asarray(terms, dtype=np.int64), temperature_k)
    half_steps = np.diff(energy) / 2.0
    endpoints = np.zeros_like(integrands)
    endpoints[1:] = integrands[1:] * half_steps[:, None]
    if _LOG in terms:
        # The logarithmic numerator starts at the first included bin.
        endpoints[1:, terms.index(_LOG)] *= energy[:-1] > 1e-12
    weights = endpoints.copy()
    weights[:-1] += integrands[:-1] * half_steps[:, None]

    if _MSD in terms and temperature_k > 1e-6:
        # The low-energy limit reads the next bin only across this threshold.
        next_bin = int(np.searchsorted(energy, 1e-8, side="right"))
        if 0 < next_bin < energy.size and energy[next_bin - 1] < 1e-8:
            previous_bin_width = half_steps[next_bin - 1]
            if next_bin > 1:
                previous_bin_width += half_steps[next_bin - 2]
            correction = KB_EV * temperature_k * previous_bin_width / energy[next_bin] ** 2
            column = terms.index(_MSD)
            weights[next_bin, column] += correction
            endpoints[next_bin, column] += correction

    if tail_size:
        # The continuation scales with the first tabulated density value.
        weights[tail_size] += np.sum(weights[:tail_size] * tail_basis[:tail_size, None], axis=0)
        return weights[tail_size:].copy(), endpoints[tail_size:].copy()
    return weights, endpoints


@njit(cache=True, parallel=True)
def _integrate_thermodynamic_rows(density, lengths, weights, endpoints):
    """Evaluate each row's physical support in one parallel pass.

    Parameters
    ----------
    density : numpy.ndarray
        VDOS rows in inverse eV on the shared energy grid.
    lengths : numpy.ndarray
        Number of physical points in each row.
    weights, endpoints : numpy.ndarray
        Interior and terminal trapezoidal weights for each integral.

    Returns
    -------
    integrals, invalid_rows : tuple of numpy.ndarray
        Integrals in sample order and a flag for each nonfinite physical row.
    """
    integrals = np.zeros((len(lengths), weights.shape[1]))
    invalid_rows = np.zeros(len(lengths), dtype=np.bool_)
    for row in prange(len(lengths)):
        last = lengths[row] - 1
        finite_row = True
        for point in range(last):
            value = density[row, point]
            finite_row &= np.isfinite(value)
            for col in range(weights.shape[1]):
                integrals[row, col] += value * weights[point, col]
        value = density[row, last]
        invalid_rows[row] = not (finite_row and np.isfinite(value))
        for col in range(weights.shape[1]):
            integrals[row, col] += value * endpoints[last, col]
    return integrals, invalid_rows


class ThermodynamicBatchCalculator:
    """Prepare thermodynamic integrals for repeated evaluation on one grid.

    Parameters
    ----------
    energy_grid : array_like
        Strictly increasing, finite, nonnegative energy coordinates in eV.
    temperature_k : float
        Finite nonnegative calculation temperature in kelvin.
    mass_amu : float, optional
        Finite positive atomic mass in amu, used for MSD.
    properties : sequence of str or None, optional
        Output column names in the desired order. None uses
        DEFAULT_THERMODYNAMIC_PROPERTIES. Also accepts free_energy and teff.

    Attributes
    ----------
    properties : tuple of str
        Property names in output column order.

    Notes
    -----
    Preparation owns the weights. Construct one calculator per grid,
    temperature, mass and property selection and reuse it across batches.
    """

    def __init__(
        self, energy_grid: np.ndarray, temperature_k: float, mass_amu: float = 1.0,
        properties: Sequence[str] | None = None,
    ) -> None:
        grid = np.asarray(energy_grid)
        if grid.dtype.kind not in "fiu":
            raise ValueError("energy_grid must contain real numeric values.")
        grid = grid.astype(np.float64, copy=False)
        if (grid.ndim != 1 or grid.size < 2 or not np.isfinite(grid).all()
                or grid[0] < 0.0 or not np.all(grid[1:] > grid[:-1])):
            raise ValueError("energy_grid must contain at least two finite, increasing, nonnegative points.")
        temperature_k = float(temperature_k)
        mass_amu = float(mass_amu)
        require_finite_nonnegative(temperature_k, name="temperature_k")
        require_finite_positive(mass_amu, name="mass_amu")
        if isinstance(properties, str):
            raise ValueError("properties must be a sequence of names, such as ['cv'].")
        self._properties = DEFAULT_THERMODYNAMIC_PROPERTIES if properties is None else tuple(properties)
        for name in self._properties:
            if not isinstance(name, str) or name not in _PROPERTY_INTEGRALS:
                raise ValueError(f"Unknown thermodynamic property {name!r}.")
        terms = tuple(dict.fromkeys(code for name in self._properties for code in _PROPERTY_INTEGRALS[name]))
        self._columns = tuple(tuple(terms.index(code) for code in _PROPERTY_INTEGRALS[name])
                              for name in self._properties)
        self._temperature_k = temperature_k
        self._mass_amu = mass_amu
        self._weights, self._endpoints = _thermodynamic_weights(grid, terms, temperature_k)

    @property
    def properties(self) -> tuple[str, ...]:
        """Return the property names in output column order."""
        return self._properties

    def evaluate(self, density_matrix: np.ndarray, sample_lengths: np.ndarray) -> np.ndarray:
        """Calculate selected properties for the physical portion of each row.

        Parameters
        ----------
        density_matrix : array_like
            Real VDOS values in inverse eV, shaped (n_samples, n_energy).
            Physical values must be finite. Padding is excluded.
        sample_lengths : array_like of int
            Physical point count per row, between two and n_energy inclusive.

        Returns
        -------
        numpy.ndarray
            Float64 matrix with rows in input order and columns in properties
            order. Input density scale is preserved.
        """
        density = np.asarray(density_matrix)
        lengths = np.asarray(sample_lengths)
        if density.ndim != 2 or density.shape[1] != self._weights.shape[0]:
            raise ValueError("density_matrix must be two-dimensional with one column per energy point.")
        if density.dtype.kind not in "fiu":
            raise ValueError("density_matrix must contain real numeric values.")
        if lengths.shape != (density.shape[0],) or (lengths.size and lengths.dtype.kind not in "iu"):
            raise ValueError("sample_lengths must contain one integer per density row.")
        if not lengths.size:
            return np.empty((0, len(self.properties)), dtype=np.float64)
        if np.any(lengths < 2) or np.any(lengths > density.shape[1]):
            raise ValueError("sample_lengths must be between two and the energy-grid length.")
        if not self.properties:
            return np.empty((len(lengths), 0), dtype=np.float64)
        integrals, invalid_rows = _integrate_thermodynamic_rows(
            density.astype(np.float64, copy=False), lengths.astype(np.int64, copy=False),
            self._weights, self._endpoints,
        )
        if np.any(invalid_rows):
            raise ValueError("density_matrix must be finite within each physical row.")
        return self._assemble_results(integrals)

    def _assemble_results(self, integrals: np.ndarray) -> np.ndarray:
        """Convert the shared quadratures to the requested properties.

        Parameters
        ----------
        integrals : numpy.ndarray
            Linear integrals in sample order.

        Returns
        -------
        numpy.ndarray
            Thermodynamic values in the requested column order.
        """
        result = np.empty((len(integrals), len(self.properties)), dtype=np.float64)
        for out_col, (name, columns) in enumerate(zip(self.properties, self._columns)):
            values = integrals[:, columns[0]]
            if name == "zero_point_energy":
                values = 0.5 * values
            elif name == "log_moment":
                area = integrals[:, columns[1]]
                nonzero = area != 0.0
                values = np.exp(np.divide(values, area, out=np.zeros_like(area), where=nonzero))
                values[~nonzero] = 0.0
            elif name == "entropy":
                values = KB_EV * values
            elif name == "internal_energy":
                values = 0.5 * integrals[:, columns[1]] + values
            elif name == "free_energy":
                kt = KB_EV * self._temperature_k
                values = 0.5 * integrals[:, columns[1]] + kt * values
            elif name == "msd":
                values = (HBAR2_AMU_EV_ANGSTROM2 / self._mass_amu) * values
            result[:, out_col] = values
        return result


def calculate_thermodynamic_batch(
    energy_grid: np.ndarray, density_matrix: np.ndarray, sample_lengths: np.ndarray,
    temperature_k: float, mass_amu: float = 1.0, properties: Sequence[str] | None = None,
) -> np.ndarray:
    """Evaluate thermodynamic descriptors for VDOS arrays on one shared grid.

    Parameters
    ----------
    energy_grid : array_like
        Strictly increasing, finite, nonnegative energy coordinates in eV.
    density_matrix : array_like
        VDOS values in inverse eV, one row per spectrum.
    sample_lengths : array_like of int
        Number of physical points in each row, before any right-side padding.
    temperature_k : float
        Finite nonnegative calculation temperature in kelvin.
    mass_amu : float, optional
        Finite positive atomic mass in amu, used for MSD.
    properties : sequence of str or None, optional
        Output column names, or DEFAULT_THERMODYNAMIC_PROPERTIES by default.
        The optional free_energy and teff columns follow the scalar kernels.

    Returns
    -------
    numpy.ndarray
        Float64 matrix with rows in input sample order and columns in requested
        property order. Positive-origin grids use the Analyzer's Debye tail.

    See Also
    --------
    ThermodynamicBatchCalculator : Reuse the weights across batches.
    """
    calculator = ThermodynamicBatchCalculator(energy_grid, temperature_k, mass_amu, properties)
    return calculator.evaluate(density_matrix, sample_lengths)
