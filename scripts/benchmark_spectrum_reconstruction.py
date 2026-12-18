"""Benchmark deterministic spectrum replay outside the ordinary test suite."""

import argparse
import json
import os
from pathlib import Path
import platform
import resource
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numba
import numpy as np
import pandas as pd
import scipy

from core.config import TaraConfig
from core.data.input_pdos import PhononSpectra
from core.math_engine.bspline_fit import BsplineFitter
from core.sampler.concrete_samplers import TaraSampler
from input_output.factory import load_file_object


def reference_spectrum(path: Path | None) -> PhononSpectra:
    """Load a physical fixture or return a 121-point synthetic reference.

    Parameters
    ----------
    path : pathlib.Path or None
        Optional path to an NCMAT, LEAPR, or CSV spectrum.

    Returns
    -------
    PhononSpectra
        Standardized, normalized reference spectrum.
    """
    if path is not None:
        _, density = load_file_object(path)
    else:
        energy = np.linspace(0.0, 0.12, 121)
        values = np.exp(-((energy - 0.035) / 0.012) ** 2)
        values += np.exp(-((energy - 0.082) / 0.015) ** 2)
        values[0] = 0.0
        density = pd.Series(values, index=energy)
    return PhononSpectra(density)


def timed_call(operation, *args, **kwargs):
    """Time one operation using a monotonic wall clock.

    Parameters
    ----------
    operation : callable
        Operation to measure.
    *args, **kwargs
        Arguments passed to the operation.

    Returns
    -------
    tuple
        Operation result and elapsed seconds.
    """
    start = perf_counter()
    result = operation(*args, **kwargs)
    return result, perf_counter() - start


def compare_rows(actual, original):
    """Summarize numerical agreement without a second full scratch matrix.

    Parameters
    ----------
    actual : SpectrumBatch
        Reconstructed density matrix.
    original : numpy.ndarray
        Original ensemble densities on the same grid.

    Returns
    -------
    tuple
        Maximum absolute error, relative error, and failed row count.
    """
    absolute_max = relative_max = 0.0
    failed = 0
    for start in range(0, len(original), 512):
        expected = original[start:start + 512]
        observed = actual.density[start:start + 512, :original.shape[1]]
        error = np.abs(observed - expected)
        absolute_max = max(absolute_max, float(error.max()))
        # Relative error near exact zeros is measured against the density atol.
        relative = error / np.maximum(np.abs(expected), 1e-12)
        relative_max = max(relative_max, float(relative.max()))
        failed += int(np.count_nonzero(np.any(error > 1e-12 + 1e-12 * np.abs(expected), axis=1)))
    return absolute_max, relative_max, failed


def measure(sampler, make_sampler, args, metrics):
    """Measure one warm repetition and compare replay with generation.

    Parameters
    ----------
    sampler : TaraSampler
        Initialized sampler with warmed numerical operators.
    make_sampler : callable
        Constructor used for cold replay.
    args : argparse.Namespace
        Case size, methods, and batch size.
    metrics : dict of lists
        Accumulated timings in seconds for each phase.

    Returns
    -------
    tuple
        Maximum absolute and relative density errors and number of failed rows.
    """
    draw = sampler._draw_block_multipliers
    draw_times = []

    def measured_draw(*args, **kwargs):
        """Record time spent drawing multipliers for one topology block."""
        result, elapsed = timed_call(draw, *args, **kwargs)
        draw_times.append(elapsed)
        return result

    with patch.object(sampler._vibration_sampler, "_draw_block_multipliers", measured_draw):
        ensemble, elapsed = timed_call(sampler.generate_ensemble, batch_size=args.batch_size)
    metrics["generation"].append(elapsed)
    metrics["design"].append(sum(draw_times))
    metrics["generation_excluding_draws"].append(elapsed - sum(draw_times))
    block = ensemble.sampling_blocks[0]
    state = dict(boundaries=block.boundaries, spatial_multipliers=block.spatial_multipliers,
                 amplitude_multipliers=block.amplitude_multipliers)
    row = {key: value[0] if key.endswith("multipliers") else value for key, value in state.items()}
    for _ in range(7):
        _, elapsed = timed_call(sampler.reconstruct_sample, **row)
        metrics["single"].append(elapsed)

    cold, elapsed = timed_call(make_sampler)
    _, replay_elapsed = timed_call(cold.reconstruct_sample, **row)
    metrics["cold_single"].append(elapsed + replay_elapsed)
    del cold

    replay, elapsed = timed_call(sampler.reconstruct_batch, **state, batch_size=args.batch_size)
    metrics["batch"].append(elapsed)
    comparison = compare_rows(replay, ensemble.pdos.to_numpy())
    del replay, ensemble

    indices = np.random.default_rng(42).integers(0, args.samples, min(args.samples, 512))
    selection = {
        key: value[indices] if key.endswith("multipliers") else value for key, value in state.items()
    }
    _, elapsed = timed_call(sampler.reconstruct_batch, **selection, batch_size=args.batch_size)
    metrics["random_batch"].append(elapsed)
    return comparison


def benchmark(args):
    """Warm the engines, repeat one case, and return a reproducible report.

    Parameters
    ----------
    args : argparse.Namespace
        Dataset and numerical configuration for the case.

    Returns
    -------
    dict
        Environment, median phase timings, process peak RSS and error statistics.
    """
    reference = reference_spectrum(args.reference)
    config = TaraConfig(n_samples=args.samples, max_energy_shift_mev=1.5,
                        max_amplitude_shift_pct=5.0)

    def make_sampler():
        """Initialize an independent sampler for this reference and method pair."""
        return TaraSampler(config, reference, args.amplitude, args.spatial)

    amp_fit = BsplineFitter.find_best_n_splines
    fit_times = []

    def measured_fit(self, *args, **kwargs):
        """Record the portion of initialization spent fitting the baseline."""
        result, elapsed = timed_call(amp_fit, self, *args, **kwargs)
        fit_times.append(elapsed)
        return result

    warmup = TaraSampler(TaraConfig(n_samples=2, max_energy_shift_mev=1.5,
                                    max_amplitude_shift_pct=5.0),
                         reference, args.amplitude, args.spatial)
    warmup.generate_ensemble()
    del warmup

    init_times = []
    metrics = {phase: [] for phase in ("single", "cold_single", "generation",
                                       "generation_excluding_draws", "design",
                                       "batch", "random_batch")}
    with patch.object(BsplineFitter, "find_best_n_splines", measured_fit):
        for _ in range(args.repeats):
            sampler, duration = timed_call(make_sampler)
            init_times.append(duration)
    errors = [measure(sampler, make_sampler, args, metrics) for _ in range(args.repeats)]
    timings = {phase: median(values) for phase, values in metrics.items()}
    timings["initialization"] = median(init_times)
    timings["precise_fit"] = median(fit_times) if fit_times else 0.0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(
        reference=str(args.reference or "synthetic"), samples=args.samples,
        points=reference.energy_grid.size, domains=sampler.partitioner.max_partitions,
        amplitude=args.amplitude, spatial=args.spatial, batch_size=args.batch_size,
        repeats=args.repeats, python=platform.python_version(), numpy=np.__version__,
        scipy=scipy.__version__, machine=platform.machine(),
        threads={key: os.environ.get(key) for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")},
        seconds=timings,
        batch_seconds_per_sample=timings["batch"] / args.samples,
        batch_samples_per_second=args.samples / timings["batch"],
        random_selection_size=min(args.samples, 512),
        peak_rss_mib=rss / (1024 ** (2 if sys.platform == "darwin" else 1)),
        max_absolute_error=max(row[0] for row in errors),
        max_relative_error=max(row[1] for row in errors),
        failed_comparisons=sum(row[2] for row in errors),
        compared_spectra=args.samples * args.repeats,
    )


def _prepare_sweep(args: argparse.Namespace, directory: Path) -> int:
    """Save a shared topology, recorded state, and a one-thread reference replay.

    Parameters
    ----------
    args : argparse.Namespace
        Benchmark sample count, reference, and methods.
    directory : pathlib.Path
        Temporary transfer directory for the worker subprocesses.

    Returns
    -------
    int
        Number of energy points in the unpadded reference spectrum.
    """
    reference = reference_spectrum(args.reference)
    config = TaraConfig(n_samples=args.samples, random_seed=0,
                        max_energy_shift_mev=1.5, max_amplitude_shift_pct=5.0)
    sampler = TaraSampler(config, reference, args.amplitude, args.spatial)
    ensemble = sampler.generate_ensemble(batch_size=args.batch_size)
    block, = ensemble.sampling_blocks
    args_for_replay = dict(
        boundaries=block.boundaries, spatial_multipliers=block.spatial_multipliers,
        amplitude_multipliers=block.amplitude_multipliers,
    )
    del ensemble

    baseline = sampler.reconstruct_batch(**args_for_replay, batch_size=args.batch_size)
    np.savez(directory / "inputs.npz", reference_grid=reference.energy_grid,
             reference_density=reference.density_values,
             original_starts_at_zero=reference.original_starts_at_zero, **args_for_replay)
    np.save(directory / "energy_grid.npy", baseline.energy_grid)
    np.save(directory / "sample_lengths.npy", baseline.sample_lengths)
    np.save(directory / "density.npy", baseline.density)
    return reference.energy_grid.size


def _measure_sweep_case(args: argparse.Namespace) -> dict:
    """Measure replay in one fresh process and verify it against the reference case.

    Parameters
    ----------
    args : argparse.Namespace
        Worker input directory, sample count, methods, batch size, and repetitions.

    Returns
    -------
    dict
        Timing, throughput, process peak memory, and numerical comparison.
    """
    directory = args.sweep_case
    with np.load(directory / "inputs.npz") as inputs:
        reference = PhononSpectra.from_standardized(
            inputs["reference_grid"], inputs["reference_density"],
            original_starts_at_zero=bool(inputs["original_starts_at_zero"]),
        )
        state = {key: inputs[key] for key in
                 ("boundaries", "spatial_multipliers", "amplitude_multipliers")}
    config = TaraConfig(n_samples=args.samples, max_energy_shift_mev=1.5,
                        max_amplitude_shift_pct=5.0)
    sampler = TaraSampler(config, reference, args.amplitude, args.spatial)
    sampler.reconstruct_batch(
        boundaries=state["boundaries"], spatial_multipliers=state["spatial_multipliers"][:2],
        amplitude_multipliers=state["amplitude_multipliers"][:2], batch_size=args.batch_size,
    )

    elapsed = []
    for repetition in range(args.repeats):
        result, duration = timed_call(sampler.reconstruct_batch, **state, batch_size=args.batch_size)
        elapsed.append(duration)
        if repetition < args.repeats - 1:
            del result
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    np.testing.assert_array_equal(result.energy_grid, np.load(directory / "energy_grid.npy"))
    np.testing.assert_array_equal(result.sample_lengths, np.load(directory / "sample_lengths.npy"))
    expected = np.load(directory / "density.npy", mmap_mode="r")
    maximum_absolute, maximum_relative, failed = compare_rows(result, expected)
    seconds = median(elapsed)
    return dict(
        batch_size=args.batch_size, numba_threads=numba.get_num_threads(),
        median_seconds=seconds, samples_per_second=args.samples / seconds,
        peak_rss_mib=rss / (1024 ** (2 if sys.platform == "darwin" else 1)),
        max_absolute_error=maximum_absolute, max_relative_error=maximum_relative,
        failed_comparisons=failed, energy_grid_exact=True, sample_lengths_exact=True,
    )


def benchmark_sweep(args: argparse.Namespace) -> dict:
    """Sweep batch sizes and Numba thread counts in isolated subprocesses.

    Parameters
    ----------
    args : argparse.Namespace
        Dataset, numerical methods, and sweep settings.

    Returns
    -------
    dict
        Environment, reference setting, and results for each combination.
    """
    batch_sizes = args.sweep_batch_sizes or [args.batch_size]
    thread_counts = args.sweep_numba_threads or [numba.get_num_threads()]
    with TemporaryDirectory(prefix="tara-replay-sweep-") as temp:
        directory = Path(temp)
        previous_threads = numba.get_num_threads()
        try:
            numba.set_num_threads(1)
            points = _prepare_sweep(args, directory)
        finally:
            numba.set_num_threads(previous_threads)
        base_command = [
            sys.executable, "-m", "scripts.benchmark_spectrum_reconstruction",
            "--sweep-case", str(directory), "--samples", str(args.samples),
            "--repeats", str(args.repeats), "--amplitude", args.amplitude, "--spatial", args.spatial,
        ]
        cases = []
        for threads in thread_counts:
            env = dict(os.environ, NUMBA_NUM_THREADS=str(threads))
            for batch_size in batch_sizes:
                result = subprocess.run(
                    [*base_command, "--batch-size", str(batch_size)],
                    env=env, check=True, capture_output=False, stdout=subprocess.PIPE, text=True,
                )
                cases.append(json.loads(result.stdout))
    return dict(
        reference=str(args.reference or "synthetic"), samples=args.samples, points=points,
        amplitude=args.amplitude, spatial=args.spatial, repeats=args.repeats,
        reference_batch_size=args.batch_size, reference_numba_threads=1,
        python=platform.python_version(), numpy=np.__version__, numba=numba.__version__,
        scipy=scipy.__version__, machine=platform.machine(),
        threads={key: os.environ.get(key) for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")},
        cases=cases,
    )


def main() -> None:
    """Run the standalone benchmark and print machine-readable results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--amplitude", choices=("fast", "precise"), default="fast")
    parser.add_argument("--spatial", choices=("diffeomorphic", "crossfade"), default="diffeomorphic")
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--sweep-batch-sizes", nargs="+", type=int,
                        help="Measure the supplied reconstruction batch sizes.")
    parser.add_argument("--sweep-numba-threads", nargs="+", type=int,
                        help="Measure the supplied Numba thread counts.")
    parser.add_argument("--sweep-case", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.samples, args.batch_size, args.repeats) <= 0:
        parser.error("sample count, batch size and repetitions must be positive")
    if min([*(args.sweep_batch_sizes or []), *(args.sweep_numba_threads or []), 1]) <= 0:
        parser.error("sweep batch sizes and thread counts must be positive")
    if args.sweep_case is not None:
        report = _measure_sweep_case(args)
    elif args.sweep_batch_sizes or args.sweep_numba_threads:
        report = benchmark_sweep(args)
    else:
        report = benchmark(args)
    print(json.dumps(report, indent=2))
    if any(case["failed_comparisons"] for case in report.get("cases", ())):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
