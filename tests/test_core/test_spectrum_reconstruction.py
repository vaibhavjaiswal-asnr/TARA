"""Regression tests for the deterministic vibrational spectrum API."""

from dataclasses import replace
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from core.config import TaraConfig
from core.data.input_pdos import PhononSpectra, PhononSpectraError
from core.data.spectra_batch import SpectrumBatch
from core.sampler.concrete_samplers import TaraSampler, VibrationSampler
from input_output.factory import load_file_object


@pytest.fixture
def reference():
    """Return a multipeak spectrum on a nonuniform grid in eV."""
    energy = 0.12 * np.linspace(0.0, 1.0, 241) ** 1.2
    density = np.full_like(energy, 0.002)
    for center in (0.017, 0.040, 0.061, 0.082, 0.109):
        density += np.exp(-((energy - center) / 0.004) ** 2)
    density[0] = 0.0
    return PhononSpectra(pd.Series(density, index=energy))


@pytest.fixture
def config():
    """Return an LHS design with two manual domains and an unperturbed gap."""
    return TaraConfig(
        n_samples=15, max_energy_shift_mev=3.0, max_amplitude_shift_pct=5.0,
        grid_partition_method="manual", manual_energy_ranges=[(0.0, 0.052), (0.06, 0.12)],
    )


def multiplier_args(block, rows=slice(None)):
    """Select block-local rows while retaining the coupled sentinel.

    Parameters
    ----------
    block : SamplingBlock
        Stored topology and perturbation state.
    rows : slice, int, or array_like, optional
        Block-local row selection.

    Returns
    -------
    dict
        Public reconstruction arguments for the selected rows.
    """
    amplitude = block.amplitude_multipliers
    return dict(
        boundaries=block.boundaries, spatial_multipliers=block.spatial_multipliers[rows],
        amplitude_multipliers=None if amplitude is None else amplitude[rows],
    )


def assert_rows(batch, ensemble, indices, *, normalized=True):
    """Compare replay with raw padded rows and public physical spectra.

    Parameters
    ----------
    batch : SpectrumBatch
        Reconstructed density rows in the specified order.
    ensemble : SpectraEnsemble
        Original generation result.
    indices : iterable of int
        Ensemble indices in reconstructed row order.
    normalized : bool, optional
        Require unit area for stochastic results.
    """
    raw = ensemble.pdos.to_numpy()
    for i, index in enumerate(indices):
        spectrum = ensemble.sample(index)
        length = batch.sample_lengths[i]
        assert length == spectrum.energy_grid.size
        energy, density = batch.energy_grid[:length], batch.density[i, :length]
        np.testing.assert_allclose(energy, spectrum.energy_grid, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(density, raw[index, :length], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(density, spectrum.density_values, rtol=1e-12, atol=1e-12)
        assert np.all(batch.density[i, length:] == 0.0)
        assert energy[0] == 0 and np.all(np.diff(energy) > 0) and np.all(np.isfinite(energy))
        assert np.all(density >= 0) and np.all(np.isfinite(density))
        area = np.trapezoid(density, energy)
        assert np.isfinite(area) and area > 0.0
        if normalized:
            assert area == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("amplitude", ["fast", "precise"])
@pytest.mark.parametrize("spatial", ["diffeomorphic", "crossfade"])
@pytest.mark.parametrize("freeze", [True, False])
def test_shared_numerical_path(reference, config, amplitude, spatial, freeze):
    """Replay all operator combinations, individual rows, and chunk sizes."""
    sampler = TaraSampler(replace(config, freeze_origin=freeze), reference, amplitude, spatial)
    ensemble = sampler.generate_ensemble(batch_size=5)
    block = ensemble.sampling_blocks[0]
    for size in (1, 7, 64, 512):
        assert_rows(sampler.reconstruct_batch(**multiplier_args(block), batch_size=size),
                    ensemble, range(len(ensemble)))
    for index in (0, 3, 14):
        args = multiplier_args(block, index)
        result = sampler.reconstruct_sample(**args)
        energy, density = sampler.reconstruct_sample_arrays(**args)
        np.testing.assert_array_equal(energy, result.energy_grid)
        np.testing.assert_array_equal(density, result.density_values)
        np.testing.assert_allclose(result.density_values, ensemble[index].density_values,
                                   rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(result.energy_grid, ensemble[index].energy_grid)


@pytest.mark.parametrize("correlation", ["independent", "random_group"])
@pytest.mark.parametrize("coupling", ["independent", "coupled"])
def test_stored_layouts_and_physical_records(reference, config, correlation, coupling):
    """Replay compact/full-domain, coupled and physical representations."""
    sampler = TaraSampler(replace(config, correlation_strategy=correlation,
                                  variable_coupling=coupling), reference)
    ensemble = sampler.generate_ensemble()
    block = ensemble.sampling_blocks[0]
    order = [4, 0, 14, 4]
    compact = multiplier_args(block, order)
    assert_rows(sampler.reconstruct_batch(**compact), ensemble, order)
    for name in ("spatial_multipliers", "amplitude_multipliers"):
        if compact[name] is not None:
            compact[name] = np.broadcast_to(compact[name], (len(order), len(block.boundaries)))
    assert_rows(sampler.reconstruct_batch(**compact), ensemble, order)
    records = [ensemble.sample_generation(i) for i in order]
    assert_rows(sampler.reconstruct_batch(
        boundaries=records[0].boundaries,
        energy_shift_mev=[row.energy_shift_mev for row in records],
        amplitude_shift_pct=[row.amplitude_shift_pct for row in records],
    ), ensemble, order)


@pytest.mark.parametrize("strategy", ["fixed", "deterministic", "random"])
def test_replay_does_not_partition_again(reference, config, strategy, monkeypatch):
    """Replay automatic topology blocks independently of planning and draws."""
    generation = replace(config, grid_partition_method="automatic",
                         domain_splitting_strategy=strategy)
    ensemble = TaraSampler(generation, reference).generate_ensemble()
    if strategy != "fixed":
        assert len(ensemble.sampling_blocks) > 1

    def unexpected(*args, **kwargs):
        """Raise if replay tries to create a stochastic or partitioning engine."""
        pytest.fail("replay constructed a stochastic engine or partitioner")

    module = "core.sampler.concrete_samplers."
    for name in ("DomainPartitioner", "get_topology_strategy",
                 "get_correlation_strategy", "ParameterSpaceSampler"):
        monkeypatch.setattr(module + name, unexpected)
    with pytest.warns(UserWarning, match="n_samples"):
        replay_config = replace(generation, n_samples=0, random_seed=81,
                                sampling_method="monte_carlo")
    sampler = TaraSampler(replay_config, reference)
    for block in ensemble.sampling_blocks:
        assert_rows(sampler.reconstruct_batch(**multiplier_args(block)), ensemble,
                    range(block.start_index, block.end_index))


def test_rng_and_cache_reuse(reference, config, monkeypatch):
    """Preserve global RNG, subsequent draws, reference arrays and fitted state."""
    from core.math_engine.bspline_fit import BsplineFitter

    original_fit = BsplineFitter.find_best_n_splines
    fits = []

    def track_fit(self, *args, **kwargs):
        """Record precise baseline fits before delegating to the original fitter."""
        fits.append(self)
        return original_fit(self, *args, **kwargs)

    monkeypatch.setattr(BsplineFitter, "find_best_n_splines", track_fit)
    sampler = TaraSampler(replace(config, sampling_method="monte_carlo"),
                          reference, "precise")
    state = np.random.get_state()
    try:
        np.random.seed(73)
        original = sampler.generate_ensemble()
        np.random.seed(73)
        block = original.sampling_blocks[0]
        inputs = multiplier_args(block)
        density = reference.density_values.copy()
        multipliers = block.spatial_multipliers.copy()
        transforms = sampler.precise_amplitude_engine._transform_cache
        cached = list(transforms.values())
        sampler.reconstruct_batch(**inputs)
        sampler.reconstruct_batch(**(inputs | {"boundaries": [[0.0, 0.04], [0.07, 0.12]]}))
        assert len(fits) == 1
        assert len(transforms) == 2
        assert any(value is cached[0] for value in transforms.values())
        np.testing.assert_array_equal(reference.density_values, density)
        np.testing.assert_array_equal(block.spatial_multipliers, multipliers)
        repeated = sampler.generate_ensemble()
        actual = repeated.sampling_blocks[0]
        np.testing.assert_array_equal(actual.spatial_multipliers, block.spatial_multipliers)
        np.testing.assert_array_equal(actual.amplitude_multipliers, block.amplitude_multipliers)
    finally:
        np.random.set_state(state)


@pytest.mark.parametrize("spatial", ["diffeomorphic", "crossfade"])
@pytest.mark.parametrize("bounds", [(3.0, 5.0), (0.0, 5.0), (3.0, 0.0)])
def test_preview_preserves_scalar_states(reference, config, spatial, bounds):
    """Retain unnormalized preview and accept independent states under coupling."""
    sampler = TaraSampler(replace(
        config, variable_coupling="coupled", max_energy_shift_mev=bounds[0],
        max_amplitude_shift_pct=bounds[1],
    ), reference, spatial_method=spatial)
    preview = sampler.generate_preview()
    block = preview.sampling_blocks[0]
    with pytest.warns(UserWarning, match="auto_normalize=False"):
        assert_rows(sampler.reconstruct_batch(**multiplier_args(block), mode="preview",
                                              batch_size=1),
                    preview, range(len(preview)), normalized=False)
        expected = preview.sample(0)
    args = multiplier_args(block, 0)
    actual = sampler.reconstruct_sample(**args, mode="preview")
    energy, density = sampler.reconstruct_sample_arrays(**args, mode="preview")
    np.testing.assert_array_equal(energy, actual.energy_grid)
    np.testing.assert_array_equal(density, actual.density_values)
    assert actual.integral == expected.integral
    np.testing.assert_array_equal(actual.energy_grid, expected.energy_grid)


@pytest.mark.parametrize("bounds", [(0.0, 5.0), (3.0, 0.0)])
def test_disabled_physical_group(reference, config, bounds):
    """Replay zero/omitted disabled shifts and reject nonzero disabled shifts."""
    sampler = TaraSampler(replace(config, max_energy_shift_mev=bounds[0],
                                  max_amplitude_shift_pct=bounds[1]), reference)
    ensemble = sampler.generate_ensemble()
    record = ensemble.sample_generation(2)
    args = {"boundaries": record.boundaries, "energy_shift_mev": record.energy_shift_mev,
            "amplitude_shift_pct": record.amplitude_shift_pct}
    disabled = "energy_shift_mev" if bounds[0] == 0 else "amplitude_shift_pct"
    actual = sampler.reconstruct_sample(**(args | {disabled: None}))
    np.testing.assert_allclose(actual.density_values, ensemble[2].density_values,
                               atol=1e-12, rtol=1e-12)
    with pytest.raises(ValueError, match="zero"):
        sampler.reconstruct_sample(**(args | {disabled: [0.0, 1e-30]}))


@pytest.mark.parametrize(("overrides", "message"), [
    ({"spatial_multipliers": None, "amplitude_multipliers": None}, "one representation"),
    ({"amplitude_shift_pct": [[0.0, 0.0]]}, "one representation"),
    ({"boundaries": [0.0, 0.12]}, "shape"),
    ({"boundaries": np.empty((0, 2))}, "at least one"),
    ({"boundaries": [[np.nan, 0.1]]}, "finite"),
    ({"boundaries": [[0.1, 0.0]]}, "start < end"),
    ({"boundaries": [[0.0, 0.1], [0.01, 0.12]]}, "overlap"),
    ({"spatial_multipliers": [[1.1, 0.0]]}, "inside"),
    ({"spatial_multipliers": [[np.inf, 0.0]]}, "finite"),
    ({"spatial_multipliers": np.array([[0.5j, 0.0]])}, "real"),
    ({"spatial_multipliers": None, "amplitude_multipliers": None,
      "energy_shift_mev": [[3.01, 0.0]], "amplitude_shift_pct": [[0.0, 0.0]]}, "inside"),
    ({"spatial_multipliers": None, "amplitude_multipliers": None,
      "energy_shift_mev": [[np.inf, 0.0]], "amplitude_shift_pct": [[0.0, 0.0]]}, "finite"),
    ({"spatial_multipliers": [[0.0]]}, "domain count"),
    ({"spatial_multipliers": [[0.0, 0.0, 0.0]]}, "domain count"),
    ({"spatial_multipliers": np.empty((0, 2))}, "at least one sample"),
    ({"amplitude_multipliers": [[0.0, 0.0], [0.0, 0.0]]}, "row counts"),
    ({"amplitude_multipliers": None}, "required"),
    ({"mode": "unknown"}, "mode"),
    ({"batch_size": True}, "batch_size"),
    ({"batch_size": np.bool_(False)}, "batch_size"),
    ({"batch_size": 0}, "batch_size"),
])
def test_invalid_inputs(reference, config, overrides, message):
    """Reject malformed replay requests before numerical evaluation."""
    sampler = TaraSampler(config, reference)
    args = dict(boundaries=config.manual_energy_ranges,
                spatial_multipliers=[[0.0, 0.0]], amplitude_multipliers=[[0.0, 0.0]])
    with pytest.raises(ValueError, match=message):
        sampler.reconstruct_batch(**(args | overrides))


def test_invalid_reference_and_result(reference, config):
    """Reject missing or nonfinite reference and generated arrays."""
    with pytest.raises(ValueError, match="reference"):
        TaraSampler(config)
    with pytest.raises(PhononSpectraError, match="Infinite"):
        PhononSpectra.from_standardized([0, np.inf], [0, 1], original_starts_at_zero=True)
    with pytest.raises(RuntimeError, match="energy grid.*infinite"):
        sampler = TaraSampler(config, reference)
        sampler._validate_batch_layout(np.array([0.0, np.nan]), np.array([[0.0, 1.0]]),
                                       np.array([2]))


@pytest.mark.parametrize("filename", [
    "C_sg194_pyrolytic_graphite.ncmat", "ncrystal_tsl_HinCH2.ncmat", "tsl-HinH2O.leapr",
])
@pytest.mark.parametrize("spatial", ["diffeomorphic", "crossfade"])
def test_physical_fixture(filename, spatial, config):
    """Use repository readers for graphite, polyethylene and liquid water."""
    _, pdos = load_file_object(Path(__file__).resolve().parents[1] / "fixtures" / filename)
    reference = PhononSpectra(pdos)
    sampler = TaraSampler(
        replace(config, n_samples=5, grid_partition_method="automatic", max_energy_shift_mev=1.0),
        reference, spatial_method=spatial,
    )
    ensemble = sampler.generate_ensemble()
    block = ensemble.sampling_blocks[0]
    assert_rows(sampler.reconstruct_batch(**multiplier_args(block)), ensemble, range(len(ensemble)))


def test_serialization_round_trip(reference, config, tmp_path):
    """Replay with a new precise fit in a fresh process using compact data only."""
    # Intentionally omit the original zero point so the reference has a Debye tail.
    reference = PhononSpectra(reference.pdos.iloc[15:])
    assert not reference.original_starts_at_zero
    model = TaraSampler(config, reference, amplitude_method="precise")
    ensemble = model.generate_ensemble()
    block = ensemble.sampling_blocks[0]
    assert np.any(np.diff(ensemble.energy_grid) != np.diff(ensemble.energy_grid)[0])
    base_length = reference.energy_grid.size
    seedless = tmp_path / "compact.npz"
    output = tmp_path / "replayed.npz"
    np.savez(
        seedless, energy=reference.energy_grid, density=reference.density_values,
        origin=reference.original_starts_at_zero, boundaries=block.boundaries,
        spatial=block.spatial_multipliers, amplitude=block.amplitude_multipliers,
        energy_bound=config.max_energy_shift_mev, amplitude_bound=config.max_amplitude_shift_pct,
    )
    expected = ensemble.pdos.to_numpy().copy()
    lengths = [ensemble.sample(i).energy_grid.size for i in range(len(ensemble))]
    del model, ensemble, block, reference

    program = """
import numpy as np
import sys
from core.config import TaraConfig
from core.data.input_pdos import PhononSpectra
from core.sampler.concrete_samplers import TaraSampler
with np.load(sys.argv[1], allow_pickle=False) as source:
    reference = PhononSpectra.from_standardized(
        source["energy"], source["density"], original_starts_at_zero=source["origin"].item()
    )
    assert not reference.original_starts_at_zero
    np.testing.assert_array_equal(reference.energy_grid, source["energy"])
    np.testing.assert_array_equal(reference.density_values, source["density"])
    sampler = TaraSampler(TaraConfig(n_samples=0, random_seed=42,
                                    max_energy_shift_mev=source["energy_bound"].item(),
                                    max_amplitude_shift_pct=source["amplitude_bound"].item()),
                          reference, amplitude_method="precise")
    batch = sampler.reconstruct_batch(boundaries=source["boundaries"],
                                      spatial_multipliers=source["spatial"],
                                      amplitude_multipliers=source["amplitude"], batch_size=7)
np.savez(sys.argv[2], density=batch.density, lengths=batch.sample_lengths)
"""
    subprocess.run([sys.executable, "-c", program, str(seedless), str(output)], check=True)
    with np.load(output) as actual:
        count = expected.shape[1]
        np.testing.assert_allclose(actual["density"][:, :count], expected, atol=1e-12, rtol=1e-12)
        assert np.all(actual["density"][:, count:] == 0.0)
        assert max(lengths) > base_length
        np.testing.assert_array_equal(actual["lengths"], lengths)


def test_coupled_errors_and_joint_scope(reference, config):
    """Reject ambiguous coupled inputs and return only vibrational replay in a joint model."""
    from input_output.leapr.material_adapter import material_model_from_leapr

    path = Path(__file__).resolve().parents[1] / "fixtures/tsl-HinH2O.leapr"
    leapr, _ = load_file_object(path)
    material = material_model_from_leapr(leapr, state="liquid", temperature=295.0)
    diffusion = {"enabled": True, "max_diffusivity_shift_pct": 5.0}
    joint_config = replace(config, diffusion=diffusion, variable_coupling="coupled",
                           grid_partition_method="automatic", n_samples=3)
    sampler = TaraSampler(joint_config, material=material)
    ensemble = sampler.generate_ensemble()
    spectra = ensemble.spectra_ensemble
    args = multiplier_args(spectra.sampling_blocks[0], 0)
    actual = sampler.reconstruct_sample(**args)
    assert isinstance(actual, PhononSpectra)
    np.testing.assert_allclose(actual.density_values, spectra[0].density_values, atol=1e-12)
    with pytest.raises(ValueError, match="Coupled"):
        sampler.reconstruct_sample(**(args | {"amplitude_multipliers": args["spatial_multipliers"]}))
    translation = TaraSampler(replace(joint_config, max_energy_shift_mev=0.0,
                                      max_amplitude_shift_pct=0.0), material=material)
    with pytest.raises(ValueError, match="active vibrational"):
        translation.reconstruct_sample(**args)
    for unsupported in (sampler, translation):
        with pytest.raises(ValueError, match="vibration-only"):
            unsupported.stream_ensemble(on_batch=lambda *_: pytest.fail("unexpected batch"))


def test_stochastic_zero_and_extrema(reference, config, monkeypatch):
    """Compare zero and extrema against ordinary stochastic operator dispatch."""
    sampler = TaraSampler(replace(config, n_samples=3), reference)
    state = np.array([[0.0, 0.0], [-1.0, 1.0], [1.0, -1.0]])
    monkeypatch.setattr(sampler._vibration_sampler, "_draw_block_multipliers",
                        lambda *args: (state, -state))
    ensemble = sampler.generate_ensemble()
    block = ensemble.sampling_blocks[0]
    assert_rows(sampler.reconstruct_batch(**multiplier_args(block)), ensemble, range(3))


def test_standardized_constructor_owns_exact_arrays(reference):
    """Keep stored array values and provenance without sharing writable storage."""
    energy, density = reference.energy_grid.copy(), reference.density_values.copy()
    restored = PhononSpectra.from_standardized(energy, density, original_starts_at_zero=False)
    assert not restored.original_starts_at_zero
    np.testing.assert_array_equal(restored.energy_grid, energy)
    np.testing.assert_array_equal(restored.density_values, density)
    energy[:] = 1.0
    density[:] = 0.0
    np.testing.assert_array_equal(restored.energy_grid, reference.energy_grid)
    np.testing.assert_array_equal(restored.density_values, reference.density_values)
    with pytest.raises(PhononSpectraError, match="unit area"):
        PhononSpectra.from_standardized(restored.energy_grid, 2 * restored.density_values,
                                       original_starts_at_zero=False)


def test_normalization_excludes_first_interval_past_sample_support():
    """Normalize each physical row and discard the padded boundary trapezoid."""
    energy = np.array([0.0, 0.125, 0.25, 0.5, 1.0])
    density = np.array([
        [0.0, 4.0, 20.0, 30.0, 40.0],
        [0.0, 2.0, 4.0, 8.0, 50.0],
        [0.0, 1.0, 2.0, 0.0, 1.0],
    ])
    lengths = np.array([2, 4, 5], dtype=np.int64)
    expected = np.zeros_like(density)
    for row, count in enumerate(lengths):
        physical = density[row, :count]
        expected[row, :count] = physical / np.trapezoid(physical, energy[:count])

    normalized = VibrationSampler._validate_generated_batch(
        SpectrumBatch(energy, density, lengths), normalize=True,
    )

    np.testing.assert_array_equal(normalized.energy_grid, energy)
    np.testing.assert_array_equal(normalized.sample_lengths, lengths)
    np.testing.assert_array_equal(normalized.density, expected)


@pytest.mark.parametrize("normalize", [False, True])
def test_generated_batch_validation_matches_prefix_integrals(normalize):
    """Use physical row endpoints and preserve output across chunk sizes."""
    rng = np.random.default_rng(216)
    energy = np.r_[0.0, np.cumsum(rng.uniform(1e-5, 1e-3, 257))]
    density = rng.random((65, len(energy)))
    lengths = rng.integers(2, len(energy) + 1, size=len(density))
    lengths[0], lengths[-1] = 2, len(energy)
    expected = np.zeros_like(density)
    for row, length in enumerate(lengths):
        prefix = density[row, :length]
        area = np.trapezoid(prefix, energy[:length]) if normalize else 1.0
        expected[row, :length] = prefix / area

    written = density.copy()
    result = VibrationSampler._validate_generated_batch(
        SpectrumBatch(energy, written, lengths), normalize=normalize,
    )
    smaller_batches = [
        VibrationSampler._validate_generated_batch(
            SpectrumBatch(energy, density[start:start + 5].copy(), lengths[start:start + 5]),
            normalize=normalize,
        ).density
        for start in range(0, len(density), 5)
    ]

    assert result.density is written
    np.testing.assert_array_equal(result.sample_lengths, lengths)
    np.testing.assert_allclose(result.density, expected, rtol=1e-12, atol=0.0)
    np.testing.assert_array_equal(result.density, np.vstack(smaller_batches))


@pytest.mark.parametrize(("invalid", "message"), [
    ([0.0, 1.0, np.nan], "NaN or infinite"),
    ([0.0, 1.0, -0.5], "negative values"),
    ([0.0, 0.0, 5.0], r"integrals at rows \[1\]"),
    ([1e308, 1e308, 0.0], r"integrals at rows \[1\]"),
])
def test_generated_batch_rejects_bad_rows_before_writing(invalid, message):
    """Reject invalid areas or padding before changing any of the rows."""
    energy = np.array([0.0, 0.5, 1.0])
    density = np.array([[0.0, 2.0, 20.0], invalid])
    original = density.copy()
    with pytest.raises(RuntimeError, match=message):
        VibrationSampler._validate_generated_batch(
            SpectrumBatch(energy, density, np.array([2, 2])), normalize=True,
        )
    np.testing.assert_array_equal(density, original)


def test_single_sample_arrays_are_independent_of_reference_and_other_calls(reference, config):
    """Replay physical shifts without changing the saved reference or later outputs."""
    sampler = TaraSampler(config, reference)
    ref_energy = reference.energy_grid.copy()
    ref_density = reference.density_values.copy()
    args = dict(boundaries=config.manual_energy_ranges,
                energy_shift_mev=np.array([0.0, 0.0]),
                amplitude_shift_pct=np.array([1.0, -1.0]))
    expected = sampler.reconstruct_sample(**args)
    energy, density = sampler.reconstruct_sample_arrays(**args)

    assert energy.dtype == density.dtype == np.float64
    np.testing.assert_array_equal(energy, expected.energy_grid)
    np.testing.assert_array_equal(density, expected.density_values)
    energy[:] = -1.0
    density[:] = 0.0

    replay_energy, replay_density = sampler.reconstruct_sample_arrays(**args)
    np.testing.assert_array_equal(replay_energy, expected.energy_grid)
    np.testing.assert_array_equal(replay_density, expected.density_values)
    np.testing.assert_array_equal(reference.energy_grid, ref_energy)
    np.testing.assert_array_equal(reference.density_values, ref_density)


@pytest.mark.parametrize(
    ("amplitude", "spatial", "correlation", "coupling"),
    [
        ("fast", "diffeomorphic", "independent", "independent"),
        ("precise", "crossfade", "random_group", "coupled"),
    ],
)
def test_stream_matches_dense_ensemble(reference, config, amplitude, spatial, correlation, coupling):
    """Keep the per-topology Latin design and normalized spectra across chunks."""
    options = replace(
        config, grid_partition_method="automatic", domain_splitting_strategy="random",
        correlation_strategy=correlation, variable_coupling=coupling, random_seed=37,
    )
    sampler = TaraSampler(options, reference, amplitude, spatial)
    expected = sampler.generate_ensemble(batch_size=5)
    assert len(expected.sampling_blocks) > 1
    expected_density = expected.pdos.to_numpy()
    expected_grid = expected.energy_grid
    blocks = []
    offsets = []
    cursor = 0

    def compare(block, start, spectra):
        """Compare physical data and make sure repeated callbacks share their block."""
        nonlocal cursor
        assert start == cursor
        stop = start + len(spectra.sample_lengths)
        assert block.start_index <= start < stop <= block.end_index
        assert spectra.density.shape[0] <= 2
        if start == block.start_index:
            blocks.append(block)
            offsets.append(start)
        else:
            assert block is blocks[-1]
        assert not spectra.energy_grid.flags.writeable
        np.testing.assert_array_equal(spectra.energy_grid[:expected_grid.size], expected_grid)
        np.testing.assert_allclose(spectra.density[:, :expected_grid.size], expected_density[start:stop],
                                   rtol=1e-12, atol=1e-12)
        for row, length in enumerate(spectra.sample_lengths):
            assert length == expected.sample(start + row).energy_grid.size
            assert np.all(spectra.density[row, length:] == 0.0)
            assert np.trapezoid(spectra.density[row, :length], spectra.energy_grid[:length]) == (
                pytest.approx(1.0, abs=1e-12)
            )
        cursor = stop

    generation = sampler.stream_ensemble(batch_size=2, on_batch=compare)

    assert generation == expected.generation
    assert cursor == len(expected)
    assert offsets == [block.start_index for block in expected.sampling_blocks]
    for actual, recorded in zip(blocks, expected.sampling_blocks, strict=True):
        assert (actual.start_index, actual.end_index) == (recorded.start_index, recorded.end_index)
        np.testing.assert_array_equal(actual.boundaries, recorded.boundaries)
        np.testing.assert_array_equal(actual.spatial_multipliers, recorded.spatial_multipliers)
        np.testing.assert_array_equal(actual.amplitude_multipliers, recorded.amplitude_multipliers)
        count = actual.end_index - actual.start_index
        bins = np.floor((actual.spatial_multipliers + 1.0) * (count / 2.0)).astype(int)
        np.testing.assert_array_equal(
            np.sort(bins, axis=0), np.broadcast_to(np.arange(count)[:, None], bins.shape),
        )


def test_stream_preserves_legacy_monte_carlo_through_callbacks(reference, config):
    """Preserve later topology draws and the final global RNG state."""
    options = replace(config, sampling_method="monte_carlo", grid_partition_method="automatic",
                      domain_splitting_strategy="random")
    blocks = []

    def consume(block, start, spectra):
        """Exercise callback-side random work between sampler draws."""
        np.random.uniform(size=23)
        if start == block.start_index:
            blocks.append(block)

    previous = np.random.get_state()
    try:
        np.random.seed(121)
        expected = TaraSampler(options, reference).generate_ensemble(batch_size=5)
        expected_state = np.random.get_state()
        np.random.seed(121)
        TaraSampler(options, reference).stream_ensemble(batch_size=2, on_batch=consume)
        actual_state = np.random.get_state()
    finally:
        np.random.set_state(previous)

    assert len(blocks) == len(expected.sampling_blocks) > 1
    for actual, recorded in zip(blocks, expected.sampling_blocks):
        np.testing.assert_array_equal(actual.boundaries, recorded.boundaries)
        np.testing.assert_array_equal(actual.spatial_multipliers, recorded.spatial_multipliers)
        np.testing.assert_array_equal(actual.amplitude_multipliers, recorded.amplitude_multipliers)
    assert actual_state[0] == expected_state[0] and actual_state[2:] == expected_state[2:]
    np.testing.assert_array_equal(actual_state[1], expected_state[1])


def test_stream_releases_density_batches(reference, config, monkeypatch):
    """Release previous outputs before evaluating another batch."""
    import weakref

    sampler = TaraSampler(config, reference)
    vibration = sampler._vibration_sampler
    evaluate = vibration._perturb_batch_arrays
    last_density = None

    def evaluate_next(*args, **kwargs):
        """Observe batch lifetimes at the start of the numerical evaluation."""
        if last_density is not None:
            assert last_density() is None
        return evaluate(*args, **kwargs)

    def consume(block, start, spectra):
        """Remember the density through a weak reference only."""
        nonlocal last_density
        last_density = weakref.ref(spectra.density)

    monkeypatch.setattr(vibration, "_perturb_batch_arrays", evaluate_next)
    sampler.stream_ensemble(batch_size=3, on_batch=consume)
    assert last_density is not None and last_density() is None


def test_stream_stops_on_callback_error(reference, config):
    """Propagate the original exception without calling the consumer again."""
    calls = []

    def reject(block, start, spectra):
        """Fail at the first consumer call."""
        calls.append(start)
        raise OSError("writer failed")

    with pytest.raises(OSError, match="writer failed"):
        TaraSampler(config, reference).stream_ensemble(batch_size=3, on_batch=reject)
    assert calls == [0]


def test_stream_validates_request_before_generation(reference, config):
    """Reject invalid batch sizes, missing consumers, and a zero sample count."""
    def unexpected(*args):
        """Fail if an invalid request reaches the consumer."""
        pytest.fail("invalid request reached the consumer")

    sampler = TaraSampler(config, reference)
    for size in (0, -1, True, 2.5):
        with pytest.raises(ValueError, match="batch_size"):
            sampler.stream_ensemble(batch_size=size, on_batch=unexpected)
    with pytest.raises(TypeError, match="on_batch"):
        sampler.stream_ensemble(on_batch=None)
    with pytest.warns(UserWarning, match="n_samples"):
        no_samples = replace(config, n_samples=0)
    with pytest.raises(ValueError, match="n_samples"):
        TaraSampler(no_samples, reference).stream_ensemble(on_batch=unexpected)
