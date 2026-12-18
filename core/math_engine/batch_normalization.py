"""Trapezoidal integration and normalization on each batch row's support."""

import numpy as np
from numba import get_num_threads, njit, prange


@njit(inline="always")
def _measure_row(density, length, interval_widths):
    """Measure one spectrum and validate its physical and padded values.

    Parameters
    ----------
    density : numpy.ndarray
        One density row, including its right-side padding.
    length : int
        Validated physical prefix length.
    interval_widths : numpy.ndarray
        Energy differences, in eV, between successive grid points.

    Returns
    -------
    area, has_nonfinite, has_negative : tuple of float and bool
        Physical trapezoidal integral and density error flags.
    """
    previous = density[0]
    has_nonfinite = not np.isfinite(previous)
    has_negative = previous < 0.0
    area = 0.0
    for point in range(1, length):
        value = density[point]
        has_nonfinite |= not np.isfinite(value)
        has_negative |= value < 0.0
        area += ((previous + value) * 0.5) * interval_widths[point - 1]
        previous = value
    for point in range(length, len(density)):
        # Validate the generated padding before clearing it.
        value = density[point]
        has_nonfinite |= not np.isfinite(value)
        has_negative |= value < 0.0
    return area, has_nonfinite, has_negative


@njit(cache=True, parallel=True)
def _measure_rows(density, lengths, interval_widths, parallel):
    """Measure and validate each row without allocating matrix work arrays.

    Parameters
    ----------
    density : numpy.ndarray
        Density matrix, including right-side padding.
    lengths : numpy.ndarray
        Physical prefix length per row.
    interval_widths : numpy.ndarray
        Shared energy differences between points in eV.
    parallel : bool
        Distribute rows across Numba threads when true.

    Returns
    -------
    areas, nonfinite, negative : tuple of numpy.ndarray
        Physical trapezoidal integrals and per-row density error flags.
    """
    row_count = len(lengths)
    areas = np.empty(row_count, dtype=np.float64)
    nonfinite = np.empty(row_count, dtype=np.bool_)
    negative = np.empty(row_count, dtype=np.bool_)
    if parallel:
        for row in prange(row_count):
            areas[row], nonfinite[row], negative[row] = _measure_row(
                density[row], lengths[row], interval_widths,
            )
    else:
        for row in range(row_count):
            areas[row], nonfinite[row], negative[row] = _measure_row(
                density[row], lengths[row], interval_widths,
            )
    return areas, nonfinite, negative


@njit(inline="always")
def _write_row(density, length, area, normalize):
    """Clear padding and optionally scale one validated physical row.

    Parameters
    ----------
    density : numpy.ndarray
        Writable density row.
    length : int
        Physical prefix length of this row.
    area : float
        Positive finite physical integral.
    normalize : bool
        Scale the physical prefix to unit area when true.
    """
    if normalize:
        for point in range(length):
            density[point] /= area
    for point in range(length, len(density)):
        density[point] = 0.0


@njit(cache=True, parallel=True)
def _write_rows(density, lengths, areas, normalize, parallel):
    """Write all validated rows using the selected threading mode.

    Parameters
    ----------
    density : numpy.ndarray
        Writable generated density matrix.
    lengths : numpy.ndarray
        Physical prefix length per row.
    areas : numpy.ndarray
        Validated physical integrals.
    normalize : bool
        Scale physical rows to unit area when true.
    parallel : bool
        Distribute rows across Numba threads when true.
    """
    if parallel:
        for row in prange(len(lengths)):
            _write_row(density[row], lengths[row], areas[row], normalize)
    else:
        for row in range(len(lengths)):
            _write_row(density[row], lengths[row], areas[row], normalize)


def normalize_batch_support(
    density: np.ndarray,
    lengths: np.ndarray,
    interval_widths: np.ndarray,
    *,
    normalize: bool,
) -> None:
    """Validate and update a batch with a validated grid and row layout.

    Parameters
    ----------
    density : numpy.ndarray
        Writable density matrix with independent rows.
    lengths : numpy.ndarray
        Number of physical points in each row, at least two.
    interval_widths : numpy.ndarray
        Positive spacings of the shared energy grid in eV.
    normalize : bool
        Scale each physical spectrum to unit integral when true.

    Raises
    ------
    RuntimeError
        If a density is nonfinite, negative, or has an invalid integral.
    ValueError
        If the input matrix cannot be written in place.
    """
    # Small replay chunks and one-thread callers avoid parallel dispatch.
    parallel = density.shape[0] >= 32 and get_num_threads() > 1
    areas, nonfinite, negative = _measure_rows(density, lengths, interval_widths, parallel)
    if np.any(nonfinite):
        raise RuntimeError("Generated phonon-density batch contains NaN or infinite values.")
    if np.any(negative):
        raise RuntimeError("Generated phonon-density batch contains negative values.")
    invalid = np.flatnonzero(~np.isfinite(areas) | (areas <= 0.0))
    if invalid.size:
        raise RuntimeError(
            "Generated phonon-density batch contains non-positive or "
            f"non-finite integrals at rows {invalid.tolist()}."
        )
    if not density.flags.writeable:
        raise ValueError("assignment destination is read-only")

    # Commit only after every row has passed validation.
    _write_rows(density, lengths, areas, normalize, parallel)
