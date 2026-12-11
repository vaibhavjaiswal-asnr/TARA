import numpy as np
import pandas as pd
import pytest

from core.math_engine.bspline_fit import BsplineAmplitudePerturber, BsplineFitter
from core.math_engine.diffeomorphic import (
    _build_monotonic_displacement_rows,
    _write_candidate_map,
    apply_spatial_warp as apply_diffeomorphic_warp,
    apply_spatial_warp_batch as apply_diffeomorphic_warp_batch,
)
from core.math_engine.fast_amplitude import FastAmplitudePerturber
from core.math_engine.segment_translation import (
    _valley_search_window,
    apply_spatial_warp as apply_segment_translation,
    apply_spatial_warp_batch as apply_segment_translation_batch,
)


def _spectrum():
    """Spectrum for the current workflow.

    Returns
    -------
    tuple
        Calculated arrays or records in the order described by the operation.
    """
    x_grid = np.linspace(0.0, 0.12, 121)
    y_density = (
        np.exp(-((x_grid - 0.035) ** 2) / 0.00008)
        + 0.8 * np.exp(-((x_grid - 0.085) ** 2) / 0.00012)
    )
    y_density[0] = 0.0
    return x_grid, y_density


def test_fast_amplitude_scalar_and_batch_paths_are_identical():
    """Test scalar/batch parity for the cached direct amplitude operator."""
    x_grid, y_density = _spectrum()
    boundaries = [(0.0, 0.06), (0.06, 0.12)]
    shifts = np.array([[0.1, -0.2], [-0.05, 0.15]])
    engine = FastAmplitudePerturber(x_grid=x_grid, y_density=y_density)

    batch = engine.apply_batch(boundaries=boundaries, shifts=shifts)

    for row, row_shifts in zip(batch, shifts):
        # Check the expected numerical agreement within the declared tolerance.
        np.testing.assert_allclose(row, engine.apply(boundaries, row_shifts), rtol=1e-12, atol=1e-12)

    zero = engine.apply_batch(boundaries, np.zeros_like(shifts))
    # Check the expected numerical agreement within the declared tolerance.
    np.testing.assert_allclose(zero, np.vstack([y_density, y_density]))


def test_bspline_amplitude_scalar_and_batch_paths_are_identical():
    """Test scalar/batch parity for the constrained B-spline amplitude operator."""
    x_grid, y_density = _spectrum()
    fitter = BsplineFitter(pd.Series(y_density, index=x_grid))
    fitter.fit(n_splines=24, degree=3, alpha=1e-6)
    engine = BsplineAmplitudePerturber(x_grid=x_grid, base_fitter=fitter)
    boundaries = [(0.0, 0.06), (0.06, 0.12)]
    shifts = np.array([[0.08, -0.05], [-0.04, 0.1]])

    batch = engine.apply_batch(boundaries=boundaries, shifts=shifts)

    for row, row_shifts in zip(batch, shifts):
        # Check the expected numerical agreement within the declared tolerance.
        np.testing.assert_allclose(row, engine.apply(boundaries, row_shifts), rtol=1e-12, atol=1e-12)


def test_diffeomorphic_batch_matches_scalar_reference():
    """
    Test the optimized diffeomorphic matrix path against the scalar reference.
    """
    x_grid, y_density = _spectrum()
    boundaries = [(0.0, 0.06), (0.06, 0.12)]
    shifts = np.array([[0.5, 0.8], [-0.4, 0.0]])
    density_matrix = np.vstack([y_density, y_density])

    output_grid, batch, lengths = apply_diffeomorphic_warp_batch(
        x_grid=x_grid,
        y_density=density_matrix,
        boundaries=boundaries,
        shifts=shifts,
        freeze_origin=True,
    )

    for sample_index, row_shifts in enumerate(shifts):
        scalar_grid, scalar_density = apply_diffeomorphic_warp(
            x_grid=x_grid,
            y_density=y_density,
            boundaries=boundaries,
            shifts=row_shifts,
            freeze_origin=True,
        )
        n_points = int(lengths[sample_index])
        # Check the expected numerical agreement within the declared tolerance.
        np.testing.assert_allclose(output_grid[:n_points], scalar_grid, rtol=1e-12, atol=1e-12)
        # Check the expected numerical agreement within the declared tolerance.
        np.testing.assert_allclose(batch[sample_index, :n_points], scalar_density, rtol=1e-10, atol=1e-12)
        assert output_grid[0] == 0.0


@pytest.mark.parametrize("freeze_origin, first_valid_attempt", [(False, 3), (True, None)])
def test_diffeomorphic_batch_widens_overlapping_transitions(freeze_origin, first_valid_attempt):
    """Check the first accepted map and the last map when widening fails."""
    dx = 1e-4
    grid = np.arange(-600, 1700) * dx
    positions = np.array([0.0, 0.0007, 0.001])
    jumps = np.array([-0.02, -0.03, -0.03])
    atol = 1e-14
    max_distortion = 0.5

    expected = np.empty_like(grid)
    width_scale = 1.0
    for attempt in range(1, (first_valid_attempt or 20) + 1):
        monotonic = _write_candidate_map(
            grid, positions, jumps, freeze_origin, atol,
            4.0 * dx, max_distortion, width_scale, expected,
        )
        assert monotonic == (attempt == first_valid_attempt)
        width_scale *= 1.35

    mapped, valid = _build_monotonic_displacement_rows(
        grid, positions, jumps[None, :], freeze_origin, atol, dx, max_distortion,
    )

    assert valid.tolist() == [first_valid_attempt is not None]
    assert mapped[0].tobytes() == expected.tobytes()
    if freeze_origin:
        np.testing.assert_array_equal(mapped[0, grid <= 0.0], grid[grid <= 0.0])


def test_diffeomorphic_batch_preserves_small_jump_cutoff():
    """Check that only a jump strictly above the cutoff affects the map."""
    dx = 1e-4
    grid = np.arange(-2, 3) * dx
    positions = np.array([-0.01])
    cutoff = 1e-15
    above_cutoff = np.nextafter(cutoff, np.inf)
    jumps = np.array([[cutoff], [above_cutoff]])

    mapped, valid = _build_monotonic_displacement_rows(
        grid, positions, jumps, False, 1e-14, dx, 0.5,
    )

    assert valid.tolist() == [True, True]
    assert mapped[0].tobytes() == grid.tobytes()
    assert mapped[1].tobytes() == (grid + above_cutoff).tobytes()


def test_segment_translation_numba_batch_matches_scipy_scalar_reference():
    """
    Test valley-aware Numba/PCHIP batching against the retained SciPy scalar path.
    """
    x_grid, y_density = _spectrum()
    boundaries = [(0.0, 0.06), (0.06, 0.12)]
    shifts = np.array([[0.4, 0.8], [-0.3, 0.2]])
    density_matrix = np.vstack([y_density, y_density])

    output_grid, batch, lengths = apply_segment_translation_batch(
        x_grid=x_grid,
        y_density=density_matrix,
        boundaries=boundaries,
        shifts=shifts,
        freeze_origin=True,
        preserve_area=True,
    )

    for sample_index, row_shifts in enumerate(shifts):
        scalar_grid, scalar_density = apply_segment_translation(
            x_grid=x_grid,
            y_density=y_density,
            boundaries=boundaries,
            shifts=row_shifts,
            freeze_origin=True,
            preserve_area=True,
        )
        n_points = int(lengths[sample_index])
        # Check the expected numerical agreement within the declared tolerance.
        np.testing.assert_allclose(output_grid[:n_points], scalar_grid, rtol=1e-12, atol=1e-12)
        # Check the expected numerical agreement within the declared tolerance.
        np.testing.assert_allclose(batch[sample_index, :n_points], scalar_density, rtol=1e-8, atol=1e-10)

        source_area = np.trapezoid(y_density, x_grid)
        result_area = np.trapezoid(batch[sample_index, :n_points], output_grid[:n_points])
        assert np.isclose(source_area, result_area, rtol=1e-6)


def test_spatial_batch_zero_shift_is_exact_identity():
    """Test zero-shift identity for both current spatial implementations."""
    x_grid, y_density = _spectrum()
    boundaries = [(0.0, 0.06), (0.06, 0.12)]
    density_matrix = np.vstack([y_density, y_density])
    shifts = np.zeros((2, 2))

    for operator in (apply_diffeomorphic_warp_batch, apply_segment_translation_batch):
        output_grid, batch, lengths = operator(
            x_grid=x_grid,
            y_density=density_matrix,
            boundaries=boundaries,
            shifts=shifts,
            freeze_origin=True,
        )
        # Require exact array identity here; numerical closeness would be insufficient.
        np.testing.assert_array_equal(output_grid[: x_grid.size], x_grid)
        # Check the expected numerical agreement within the declared tolerance.
        np.testing.assert_allclose(batch[:, : x_grid.size], density_matrix, rtol=0.0, atol=0.0)
        # Require exact array identity here; numerical closeness would be insufficient.
        np.testing.assert_array_equal(lengths, np.full(2, x_grid.size))


@pytest.mark.parametrize(
    "boundary, radius, expected",
    [(0.5, 0.25, (2, 4)), (0.25, 0.0625, (2, 2)), (0.375, 0.0625, (-1, -1))],
)
def test_crossfade_valley_window_preserves_inclusive_bounds(boundary, radius, expected):
    """Keep exact endpoints and empty windows on a nonuniform grid."""
    grid = np.array([0.0, 0.125, 0.25, 0.5, 0.75, 1.0, 1.25])
    assert _valley_search_window(grid, np.array([boundary]), 0, radius, 0.125) == expected


def test_crossfade_reuses_cover_and_gaussian_weights_for_batch(monkeypatch):
    """Reuse batch setup while honoring each row's shifts and valleys."""
    from core.math_engine import segment_translation

    energy, density = _spectrum()
    # The requested order differs from the energy order. One gap is fixed,
    # and the last domain extends beyond the source grid.
    boundaries = [(0.088, 0.125), (0.0, 0.055), (0.055, 0.075)]
    shifts = np.array([[0.0, 0.0, 0.0], [1.4, -0.5, -0.5], [-0.8, 1.2, 0.0]])
    densities = np.stack([density, density * (1.0 + energy), density[::-1]])

    scalar = [
        apply_segment_translation(energy, row, boundaries, row_shifts, freeze_origin=False)
        for row, row_shifts in zip(densities, shifts)
    ]
    segments, masks, diagnostics = segment_translation.build_translation_plan(
        energy, densities[1], boundaries, shifts[1],
    )
    assert [(s.start, s.end, s.shift_eV) for s in segments] == [
        (0.0, 0.075, -0.0005), (0.075, 0.088, 0.0), (0.088, 0.12, 0.0014),
    ]
    assert masks.shape == (len(segments), energy.size)
    assert len(diagnostics.effective_boundaries) == len(segments) - 1

    prepare_cover = segment_translation._prepare_covering_segments
    prepare_kernel = segment_translation._gaussian_smoothing_kernel
    cover_calls = []
    kernel_calls = []

    def record_cover(*args, **kwargs):
        """Count creations of the shared domain layout."""
        cover_calls.append(None)
        return prepare_cover(*args, **kwargs)

    def record_kernel(sigma_eV, dx):
        """Count preparations of the shared smoothing weights."""
        kernel_calls.append((sigma_eV, dx))
        return prepare_kernel(sigma_eV, dx)

    def unexpected_masks(*args, **kwargs):
        """Fail if the batch evaluator requests unused diagnostics."""
        raise AssertionError("Batch reconstruction does not need trusted masks.")

    monkeypatch.setattr(segment_translation, "_prepare_covering_segments", record_cover)
    monkeypatch.setattr(segment_translation, "_gaussian_smoothing_kernel", record_kernel)
    monkeypatch.setattr(segment_translation, "_trusted_segment_masks", unexpected_masks)
    grid, batch, lengths = apply_segment_translation_batch(
        energy, densities, boundaries, shifts, freeze_origin=False,
    )
    assert len(cover_calls) == len(kernel_calls) == 1
    for row, (expected_grid, expected_density) in enumerate(scalar):
        length = lengths[row]
        assert length == expected_grid.size
        np.testing.assert_array_equal(grid[:length], expected_grid)
        np.testing.assert_allclose(batch[row, :length], expected_density, rtol=1e-8, atol=1e-10)
        assert np.all(batch[row, length:] == 0.0)
