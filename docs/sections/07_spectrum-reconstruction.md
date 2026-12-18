# Deterministic phonon spectrum reconstruction

Use the initialized `TaraSampler` to replay the deterministic part of a vibrational perturbation. Each request supplies one topology and its recorded perturbations. You can reconstruct a subset with a different seed or with `n_samples=0`. The latter disables new stochastic generation and emits the existing zero-sample configuration warning. For joint vibration and diffusion configurations these methods return only the vibrational spectrum.

## Stream a newly generated vibrational ensemble

Use `stream_ensemble()` when a consumer can process one batch at a time and
does not need the complete density matrix. This generates new stochastic
samples. Use reconstruction to replay parameters already stored on disk.

```python
def process_batch(block, start_index, spectra):
    # Store block.boundaries and its multipliers once, on the first callback.
    if start_index == block.start_index:
        write_sampling_block(block)

    for offset, length in enumerate(spectra.sample_lengths):
        write_spectrum(
            start_index + offset,
            spectra.energy_grid[:length],
            spectra.density[offset, :length],
        )

generation = sampler.stream_ensemble(batch_size=512, on_batch=process_batch)
```

The example uses writer functions supplied by the caller. Each synchronous
callback receives the same `SamplingBlock` for batches from that topology,
a global start index within the ensemble, and a normalized `SpectrumBatch`.
The shared energy grid is read-only and can have unused capacity at the end.
The unperturbed reference is separate. The method returns
`EnsembleGeneration` after the last callback completes. A callback error
stops evaluation and propagates, so a writer should publish its output only
after successful completion.

The full topology block is still drawn before any of its numerical batches.
This preserves Latin hypercube strata and the recorded perturbations as
batch sizes change. Legacy Monte Carlo restores NumPy's global RNG state
after each callback. Use a separate generator if the callback itself needs
random numbers. The callback should leave the sampler's configuration and
reference spectrum intact.

Streaming supports vibration-only sampling. It keeps one evaluated density
batch at a time unless the caller retains batches. Peak memory also includes
the current topology's parameter arrays and the numerical operators' working
arrays. Existing `generate_ensemble()` callers can still request the full
in-memory ensemble.

## Replay a stochastic topology block

```python
block = ensemble.sampling_blocks[0]
batch = sampler.reconstruct_batch(
    boundaries=block.boundaries,
    spatial_multipliers=block.spatial_multipliers,
    amplitude_multipliers=block.amplitude_multipliers,
    batch_size=512,
)
```

`SpectrumBatch` exposes a one-dimensional `energy_grid` in eV, a `density` matrix in eV⁻¹ of shape `(n_samples, n_energy)`, and a one-dimensional integer `sample_lengths` array. Use each length to slice the physical support. Extra grid capacity can remain after the longest physical sample, and all density padding is zero.

```python
global_index = block.start_index
local_index = global_index - block.start_index
n = batch.sample_lengths[local_index]
energy = batch.energy_grid[:n]
density = batch.density[local_index, :n]

amplitude = block.amplitude_multipliers
sample = sampler.reconstruct_sample(
    boundaries=block.boundaries,
    spatial_multipliers=block.spatial_multipliers[local_index],
    amplitude_multipliers=None if amplitude is None else amplitude[local_index],
)
```

The sample is a `PhononSpectra` containing only its physical support. The stochastic modes integrate each physical density row to unity. Record the mode as `"preview"` for historical preview states, which use scalar operators and preserve their original areas. Preview batches evaluate one row at a time and maintain the supplied row order.

Bounds have shape `(n_domains, 2)` in eV. Reconstruction uses them in the stored order and accepts gaps. Multipliers are dimensionless with one value per domain, or one shared value per row under `random_group`. Coupled stochastic multiplier records use `amplitude_multipliers=None`. Preview states can specify separate amplitude and spatial values even if stochastic generation was configured as coupled.

## Replay one spectrum as arrays

Use `reconstruct_sample_arrays()` when you need only the energy and density
values. It takes the same inputs as `reconstruct_sample()` and returns two
one-dimensional float64 arrays trimmed to the physical support, in eV and
eV⁻¹. It uses the same stochastic or preview operators and avoids building a
`PhononSpectra` object.

```python
energy, density = sampler.reconstruct_sample_arrays(
    boundaries=block.boundaries,
    spatial_multipliers=block.spatial_multipliers[local_index],
    amplitude_multipliers=None if amplitude is None else amplitude[local_index],
)
```

Use `reconstruct_sample()` when a downstream API expects a `PhononSpectra`.
For multiple rows that share a topology, use `reconstruct_batch()`.

## Replay physical shifts

```python
record = ensemble.sample_generation(global_index)
sample = sampler.reconstruct_sample(
    boundaries=record.boundaries,
    energy_shift_mev=record.energy_shift_mev,
    amplitude_shift_pct=record.amplitude_shift_pct,
)
```

A percentage of `5.0` means 5%. An enabled independent perturbation needs its input array. A disabled physical perturbation may be omitted or supplied as zero. With both perturbations enabled, a coupled physical record must correspond to the same multiplier for amplitude and energy. The API raises `ValueError` for invalid representations, domains, shifts, and inactive vibrational sampling. Invalid numerical output raises `RuntimeError`.

## Replay in a fresh process

```bash
python -m scripts.reconstruct_spectrum_example write graphite-replay.npz
python -m scripts.reconstruct_spectrum_example read graphite-replay.npz
```

Persist the standardized reference energy and density as float64 plus `original_starts_at_zero`. Restore them with `PhononSpectra.from_standardized()` to preserve the original arrays and provenance through the sampler initialization. The constructor checks structure and area without repeating low-energy extrapolation or normalization. The deterministic settings to store are the amplitude method, spatial method, shift bounds, origin setting, coupling, correlation layout and evaluation mode. Save each topology's boundaries and the multiplier rows in your format of choice. Store the TARA commit, NumPy, SciPy and Python versions alongside them for reproducibility. Record the seed, original partitioning scheme and sampling design separately when they matter to the scientific provenance.

The original multipliers preserve the stochastic state exactly. Physical shifts can incur roundoff when mapped back to multipliers. Evaluated densities are compared numerically across chunk sizes and fresh sampler initialization. Bitwise equality across runtime versions or architectures is outside the API guarantee.

## Keep large requests bounded

```python
chunk_size = 512
amplitude = block.amplitude_multipliers
for start in range(0, len(block.spatial_multipliers), chunk_size):
    rows = slice(start, start + chunk_size)
    batch = sampler.reconstruct_batch(
        boundaries=block.boundaries,
        spatial_multipliers=block.spatial_multipliers[rows],
        amplitude_multipliers=None if amplitude is None else amplitude[rows],
        batch_size=chunk_size,
    )
    # Consume this batch before requesting the next one.
```

`batch_size` bounds stochastic working chunks. The returned matrix still contains all requested rows. Reuse an initialized sampler across requests to reuse the precise baseline fit and the cached topology-dependent transforms.

Run the standalone benchmark from the repository root. Each invocation reports process peak RSS and median timings for one case.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m scripts.benchmark_spectrum_reconstruction \
  --samples 10000 --batch-size 512 --amplitude fast --spatial diffeomorphic
```

To tune bulk replay, sweep batch sizes and Numba thread counts on a representative
reference spectrum. Each combination replays the same recorded inputs in a
fresh process.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m scripts.benchmark_spectrum_reconstruction \
  --reference tests/fixtures/C_sg194_pyrolytic_graphite.ncmat --samples 1000 \
  --amplitude fast --spatial diffeomorphic --sweep-batch-sizes 256 512 \
  --sweep-numba-threads 1 4
```

The sweep reports median warm replay time, samples per second, and peak RSS for
each worker process. RSS includes Python, imported libraries, sampler setup and
the reconstructed output. The reference-case setup and comparisons are outside
the timed runs. The benchmark uses temporary disk space for one dense reference
batch and removes those files on exit.

The comparison requires exact energy grids and support lengths. Density
differences use an absolute and relative tolerance of `1e-12`. Repeat the
command with your actual spectrum and spatial method. Budget Numba threads
across all processes if the caller runs several reconstructors concurrently.
