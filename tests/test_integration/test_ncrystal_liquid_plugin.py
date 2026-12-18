"""Integration tests for the compiled NCrystal Liquids plugin."""


from pathlib import Path
import numpy as np


# Generated NCMAT acceptance

def test_live_generated_reference_ncmat_passes_create_info_and_scatter(tmp_path, liquids_plugin):
    """V1, V4 and V5: generated data, not just a hand-written valid fixture."""
    NC = liquids_plugin
    from input_output.ncrystal.liquids import load_liquid_ncmat, replace_vdos
    fixture = Path(__file__).parents[1]/'fixtures'/'liquid_water_295K_illustrative.ncmat'
    source = load_liquid_ncmat(fixture)
    # This aligned 0.423eV grid is valid without regridding or changed moments.
    energies = np.arange(1, 1202) * (0.423/1201)
    density = np.exp(-energies/0.06)*energies**2
    density /= np.trapezoid(density, energies)
    generated = replace_vdos(source, 'H', energies, density)
    path = tmp_path/'sample_000.ncmat'
    path.write_text(generated)
    info = NC.createInfo(str(path))  # Previous V4 immediate failure point.
    assert info is not None
    scatter = NC.createScatter(f'{path};temp=295K')
    xs = np.asarray([scatter.crossSectionIsotropic(e) for e in (.005, .025, .1)])
    assert np.all(np.isfinite(xs)) and np.all(xs >= 0)
    assert xs.max() > 0


# Plugin cross sections and final states

def test_actual_native_plugin_scattering(liquids_plugin):
    from processing.backends.ncrystal_processor import NcrystalProcessor
    path = Path(__file__).parents[1] / 'fixtures' / 'liquid_water_295K_illustrative.ncmat'
    processor = NcrystalProcessor()
    state = processor.create_native_scattering_state(str(path), 295, verify_plugin=True)
    xs = processor.native_cross_sections(state, np.geomspace(1e-5, .2, 12))
    assert xs.shape == (12,) and np.isfinite(xs).all() and np.any(xs > 0)
    eo, mu = processor.native_final_states(state, .025, 40)
    assert eo.shape == mu.shape == (40,)
    assert np.isfinite(eo).all() and (eo >= 0).all()
    assert (np.abs(mu) <= 1).all()


def _assert_native_batch_parity(NC, path, temperature):
    """Compare actual scalar and batched physics and the following RNG stream."""
    import pytest
    from processing.backends.ncrystal_processor import NcrystalProcessor, NCrystalNativeState

    if NC.__version__ != "4.4.6":
        pytest.skip("NC-03 native batching is enabled only on the audited NCrystal 4.4.6 API.")
    cfg = f"{path};temp={temperature}K"
    scalar = NC.createScatterIndependentRNG(cfg, seed=260214)
    vector = NC.createScatterIndependentRNG(cfg, seed=260214)
    state = NCrystalNativeState(cfgstr=cfg, scatter=vector)
    assert NcrystalProcessor._supports_native_batch(vector)
    for energies in (np.array([.0253]), np.geomspace(1e-5, .2, 30)[::-2],
                     np.array([.1, .0253, .1, 1e-5])):
        expected = np.array([scalar.crossSectionIsotropic(float(e)) for e in energies])
        actual = NcrystalProcessor.native_cross_sections(state, energies)
        np.testing.assert_array_equal(actual, expected)
        assert actual.tobytes() == expected.tobytes()
    for energy in (1e-4, .0253, .1):
        for count in (1, 1000):
            assert scalar.getRNGState() is not None
            assert scalar.getRNGState() == vector.getRNGState()
            expected = np.asarray([scalar.sampleScatterIsotropic(energy) for _ in range(count)])
            eout, mu = NcrystalProcessor.native_final_states(state, energy, count)
            assert eout.tobytes() == expected[:, 0].tobytes()
            assert mu.tobytes() == np.clip(expected[:, 1], -1, 1).tobytes()
            assert scalar.getRNGState() == vector.getRNGState()
            assert scalar.sampleScatterIsotropic(energy) == vector.sampleScatterIsotropic(energy)
            assert scalar.getRNGState() == vector.getRNGState()


def _assert_liquid_native_batch_parity():
    """Replay the actual liquid RNG in a dedicated Python process."""
    import random
    import NCrystal as NC
    from processing.backends.ncrystal_processor import NcrystalProcessor, NCrystalNativeState

    path = Path(__file__).resolve().parents[1] / 'fixtures' / 'liquid_water_295K_illustrative.ncmat'
    cfg = f"{path};temp=295K"
    seed = 260214
    rng = random.Random(seed)
    draws = []

    def reset():
        rng.seed(seed)
        draws.clear()

    def next_random():
        # NCrystal expects (0, 1]. The current Liquids plugin samples with
        # an internal Scatter's default RNG, not the supplied outer RNG.
        value = (rng.getrandbits(53) + 1) / (1 << 53)
        draws.append(value)
        return value

    NC.setDefaultRandomGenerator(next_random)

    def run(mode, energy, count):
        # Do not let a cached plugin process retain another case's RNG.
        NC.clearCaches()
        reset()
        scatter = NC.createScatterIndependentRNG(cfg, seed=seed)
        state = NCrystalNativeState(cfgstr=cfg, scatter=scatter)
        assert NcrystalProcessor._supports_native_batch(scatter)
        initial = scatter.getRNGState()
        assert initial is not None
        reset()  # Compare sampling draws, not material construction draws.
        if mode == "scalar":
            raw = np.asarray([scatter.sampleScatterIsotropic(energy) for _ in range(count)])
            eout, mu = raw[:, 0], np.clip(raw[:, 1], -1, 1)
        else:
            eout, mu = NcrystalProcessor.native_final_states(state, energy, count)
        assert eout.shape == mu.shape == (count,)
        assert eout.dtype == mu.dtype == np.dtype(np.float64)
        final = scatter.getRNGState()
        assert draws or final != initial, "Neither controlled RNG stream advanced"
        receipt = (initial, eout.tobytes(), mu.tobytes(), final,
                   tuple(draws), rng.getstate())
        subsequent = scatter.sampleScatterIsotropic(energy)
        return receipt + (subsequent, scatter.getRNGState(), tuple(draws), rng.getstate())

    # Keep the original exact cross-section checks, independent of sampling.
    scatter = NC.createScatterIndependentRNG(cfg, seed=seed)
    state = NCrystalNativeState(cfgstr=cfg, scatter=scatter)
    assert NcrystalProcessor._supports_native_batch(scatter)
    for energies in (np.array([.0253]), np.geomspace(1e-5, .2, 30)[::-2],
                     np.array([.1, .0253, .1, 1e-5])):
        expected = np.array([scatter.crossSectionIsotropic(float(e)) for e in energies])
        actual = NcrystalProcessor.native_cross_sections(state, energies)
        np.testing.assert_array_equal(actual, expected)
        assert actual.tobytes() == expected.tobytes()
    for energy in (1e-4, .0253, .1):
        for count in (1, 1000):
            expected = run("scalar", energy, count)
            assert run("scalar", energy, count) == expected, (energy, count, "scalar replay")
            assert run("tara", energy, count) == expected, (energy, count, "batch replay")


def test_live_liquid_native_batch_exact_parity(liquids_plugin):
    import subprocess
    import sys
    import pytest

    if liquids_plugin.__version__ != "4.4.6":
        pytest.skip("NC-03 native batching is enabled only on the audited NCrystal 4.4.6 API.")
    # The default RNG callback and native caches are process-global. Keep
    # the controlled replay out of the parent pytest process altogether.
    test_file = Path(__file__).resolve()
    subprocess.run(
        [sys.executable, "-c",
         "import runpy, sys; runpy.run_path(sys.argv[1])['_assert_liquid_native_batch_parity']()",
         str(test_file)],
        cwd=test_file.parents[2], check=True, timeout=300,
    )


def test_live_solid_native_batch_exact_parity():
    import pytest
    NC = pytest.importorskip("NCrystal")
    fixtures = Path(__file__).parents[1] / 'fixtures'
    for name in ('C_sg194_pyrolytic_graphite.ncmat', 'ncrystal_tsl_HinCH2.ncmat'):
        _assert_native_batch_parity(NC, fixtures / name, 293.6)
