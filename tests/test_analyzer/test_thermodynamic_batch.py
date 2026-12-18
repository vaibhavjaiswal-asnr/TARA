"""Scalar parity for array-only spectrum thermodynamics."""

from pathlib import Path

import numba
import numpy as np
import pytest

from analyzer.physics import thermodynamics as thermo
from core.config import TaraConfig
from core.data.input_pdos import PhononSpectra
from core.sampler.concrete_samplers import TaraSampler
from input_output.leapr.core import LeaprFile


ALL_PROPERTIES = (*thermo.DEFAULT_THERMODYNAMIC_PROPERTIES, "free_energy", "teff")


def _scalar_values(row, grid, temperature, mass):
    """Evaluate the independent scalar kernels with the Analyzer's Debye tail.

    Parameters
    ----------
    row, grid : numpy.ndarray
        Physical VDOS values and energies in eV.
    temperature, mass : float
        Calculation temperature in kelvin and atomic mass in amu.

    Returns
    -------
    tuple of float
        Scalar results in ALL_PROPERTIES order.
    """
    row, grid = thermo._with_debye_tail(row, grid)
    return (
        thermo.calc_zero_point_energy_numba(row, grid),
        *(thermo.calc_phonon_moment_numba(row, grid, n) for n in (-2, -1, 1, 2)),
        thermo.calc_log_moment_numba(row, grid),
        thermo.calc_cv_numba(row, grid, temperature),
        thermo.calc_entropy_numba(row, grid, temperature),
        thermo.calc_internal_energy_numba(row, grid, temperature),
        thermo.calc_msd_numba(row, grid, temperature, mass),
        thermo.calc_free_energy_numba(row, grid, temperature),
        thermo.calc_teff_numba(row, grid, temperature),
    )


@pytest.fixture(autouse=True)
def numba_threads():
    """Use a bounded thread pool for small test cases and restore the caller's setting.

    Yields
    ------
    int
        Maximum test thread count.
    """
    initial = numba.get_num_threads()
    count = min(initial, 4)
    numba.set_num_threads(count)
    try:
        yield count
    finally:
        numba.set_num_threads(initial)


@pytest.mark.parametrize("grid", [
    np.linspace(0.0, 0.13, 30),
    np.array([0.0, 1e-13, 1e-12, 3e-12, 5e-9, 1e-8, 1.2e-8, 1e-7, 5e-5, .012, .1]),
    np.array([4.3e-8, 3e-6, .0007, .01, .037, .08, .1]),
])
@pytest.mark.parametrize(("temperature", "mass"), [(0.0, 1.0), (1e-6, 12.011), (1.1e-6, 1.0), (293.6, 12.011), (1500., 1.)])
def test_thermodynamic_batch_matches_scalars(grid, temperature, mass):
    """Preserve cutoffs, finite support, input scale, and positive-origin continuation.

    Parameters
    ----------
    grid : numpy.ndarray
        Shared uniform or nonuniform energies in eV.
    temperature, mass : float
        Calculation temperature in kelvin and atomic mass in amu.
    """
    lengths = np.arange(2, len(grid) + 1)
    density = np.arange(1, len(lengths) + 1)[:, None] * 1000. * grid**2
    for i, size in enumerate(lengths):
        density[i, size:] = np.nan
    density[-1] = 0.0
    expected = [_scalar_values(density[i, :n], grid[:n], temperature, mass) for i, n in enumerate(lengths)]
    actual = thermo.calculate_thermodynamic_batch(grid, density, lengths, temperature, mass, ALL_PROPERTIES)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-20)
    np.testing.assert_array_equal(actual[-1], 0.)
    assert actual.dtype == np.float64


def test_thermodynamic_batch_uses_physical_endpoint():
    """Avoid subtracting a large padded interval from a small physical endpoint."""
    grid = np.array([0., .001, .002, 1e15])
    density = np.array([[0., .25, 1.5, np.nan]])
    actual = thermo.calculate_thermodynamic_batch(grid, density, [3], 293.6)
    expected = _scalar_values(density[0, :3], grid[:3], 293.6, 1.)[:10]
    np.testing.assert_allclose(actual[0], expected, rtol=1e-12, atol=1e-20)


def test_thermodynamic_batch_ignores_out_of_support_msd_neighbor():
    """Include the acoustic-limit term only when its successor is physical."""
    grid = np.array([0., 5e-9, 1.2e-8, 3e-6, .01])
    density = np.tile(grid**2 * 1e4, (2, 1))
    density[0, 2:] = np.inf
    actual = thermo.calculate_thermodynamic_batch(grid, density, [2, 3], 293.6, properties=("msd",))
    expected = [thermo.calc_msd_numba(row[:n], grid[:n], 293.6) for row, n in zip(density, (2, 3))]
    np.testing.assert_allclose(actual[:, 0], expected, rtol=1e-12, atol=1e-20)
    assert actual[0, 0] == 0.


def test_streamed_thermodynamic_subsets_match_scalars(numba_threads):
    """Reuse a calculator across graphite callbacks and preserve sample ordering.

    Parameters
    ----------
    numba_threads : int
        Available test worker count.
    """
    path = Path(__file__).parents[1] / "fixtures" / "input_2.leapr"
    reference = PhononSpectra(LeaprFile.from_file(str(path)).pdos)
    reference_values = thermo.calculate_thermodynamic_batch(
        reference.energy_grid, reference.density_values[None, :], [len(reference.energy_grid)], 293.6,
    )
    np.testing.assert_allclose(reference_values[0], _scalar_values(
        reference.density_values, reference.energy_grid, 293.6, 1.,
    )[:10], rtol=1e-12, atol=1e-20)
    config = TaraConfig(n_samples=9, max_energy_shift_mev=1.5, max_amplitude_shift_pct=5., random_seed=37)
    properties = ("free_energy", "msd", "log_moment", "moment_2", "internal_energy", "msd")
    property_columns = [ALL_PROPERTIES.index(name) for name in properties]
    calculator = None
    starts = []

    def compare_batch(_block, start, batch):
        """Compare a new streaming callback with the scalar functions.

        Parameters
        ----------
        _block : SamplingBlock
            Topology for the callback's samples.
        start : int
            Global index of the batch's first sample.
        batch : SpectrumBatch
            Shared-grid VDOS rows and physical support lengths.
        """
        nonlocal calculator
        starts.append(start)
        if calculator is None:
            calculator = thermo.ThermodynamicBatchCalculator(batch.energy_grid, 293.6, properties=properties)
        assert calculator.properties == properties
        numba.set_num_threads(1)
        single = calculator.evaluate(batch.density, batch.sample_lengths)
        numba.set_num_threads(numba_threads)
        parallel = calculator.evaluate(batch.density, batch.sample_lengths)
        expected = np.asarray([
            _scalar_values(row[:n], batch.energy_grid[:n], 293.6, 1.)
            for row, n in zip(batch.density, batch.sample_lengths)
        ])[:, property_columns]
        np.testing.assert_array_equal(single, parallel)
        np.testing.assert_allclose(parallel, expected, rtol=1e-12, atol=1e-20)

    TaraSampler(config, reference).stream_ensemble(batch_size=4, on_batch=compare_batch)
    assert starts == [0, 4, 8]


def test_thermodynamic_batch_strided_rows_and_empty_outputs():
    """Accept non-contiguous real arrays and give empty results the correct shape."""
    grid = np.linspace(0., .1, 12)
    base = np.tile(grid**2, (6, 1))
    density = base[::2, ::2]
    lengths = np.array([6, 4, 5], dtype=np.int16)
    calculator = thermo.ThermodynamicBatchCalculator(grid[::2], 293.6, properties=("cv",))
    actual = calculator.evaluate(density, lengths)
    expected = [_scalar_values(np.ascontiguousarray(row[:n]), grid[::2][:n].copy(), 293.6, 1.)[6]
                for row, n in zip(density, lengths)]
    np.testing.assert_allclose(actual[:, 0], expected, rtol=1e-12, atol=1e-20)
    assert calculator.evaluate(density[:0], []).shape == (0, 1)
    assert thermo.calculate_thermodynamic_batch(grid[::2], density, lengths, 293.6, properties=()).shape == (3, 0)


@pytest.mark.parametrize(("argument", "bad_value"), [
    ("energy_grid", [0., .1, .1]), ("energy_grid", [-.1, 0., .1]),
    ("energy_grid", [0., .1, np.inf]), ("energy_grid", [0., 1.j, .1]),
    ("temperature_k", -1.), ("temperature_k", np.nan), ("mass_amu", 0.), ("mass_amu", np.inf),
    ("sample_lengths", [1]), ("sample_lengths", [4]), ("sample_lengths", [3.0]),
    ("sample_lengths", [3, 3]), ("sample_lengths", [True]),
    ("density_matrix", [0., 1., 0.]), ("density_matrix", [[0., np.nan, 0.]]),
    ("properties", "cv"), ("properties", ["unknown"]),
])
def test_invalid_thermodynamic_batch_inputs(argument, bad_value):
    """Reject invalid dimensions, parameters, values, and property names.

    Parameters
    ----------
    argument : str
        Batch argument to replace.
    bad_value : object
        Replacement that violates the argument's contract.
    """
    options = dict(energy_grid=[0., .1, .2], density_matrix=[[0., 1., 0.]],
                   sample_lengths=[3], temperature_k=293.6, mass_amu=1.)
    options[argument] = bad_value
    with pytest.raises(ValueError, match=argument if bad_value != ["unknown"] else "property"):
        thermo.calculate_thermodynamic_batch(**options)
