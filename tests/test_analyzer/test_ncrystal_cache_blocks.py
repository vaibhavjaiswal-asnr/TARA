"""Check isolated cache blocks through the built-in Analyzer, not just the writer."""
from contextlib import contextmanager
from dataclasses import fields
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from analyzer.ensemble_analyzer import EnsembleAnalyzer, _isolated_block
from core.data.input_pdos import PhononSpectra
from core.data.spectra_ensemble import EnsembleGeneration, SamplingBlock, SpectraEnsemble
from parallel_execution import resolve_n_jobs


@pytest.mark.parametrize("fail", [False, True])
def test_block_worker_preserves_order_and_cleans_on_failure(fail):
    trace = []

    class Runner:
        @contextmanager
        def analysis_block(self):
            trace.append("enter")
            try:
                yield
            finally:
                trace.append("exit")

        def execute(self, index, spectrum, **kwargs):
            trace.append(("execute", index))
            return index

        def cleanup(self, output):
            trace.append(("cleanup", output))

    class Parser:
        def parse(self, index, output, **kwargs):
            trace.append(("parse", index))
            if fail and index == 2:
                raise ValueError("parse failed")
            return index

    def evaluate():
        return _isolated_block([(7, None), (2, None), (5, None)], Runner(), Parser(), {}, {}, True)

    if fail:
        with pytest.raises(ValueError, match="parse failed"):
            evaluate()
    else:
        assert evaluate() == [7, 2, 5]
    completed = [7, 2] if fail else [7, 2, 5]
    assert trace == ["enter", *(step for i in completed for step in
                               [("execute", i), ("parse", i), ("cleanup", i)]), "exit"]


def _control_ensemble(source, atom):
    from input_output.ncrystal.core import NCrystalFile

    raw = NCrystalFile.from_file(str(source)).pdos_for_atom(atom)
    reference = PhononSpectra(raw)
    energy = reference.energy_grid
    density = reference.density_values
    # Deterministic cache-invalidation fixture, not an LHS design. Identical
    # A rows alternate with genuinely distinct spectra in nonconsecutive IDs.
    tilts = [0., .02, 0., .04, .05, .06, .07, .08, .09]
    matrix = np.stack([density * (1. + t * energy / energy[-1]) for t in tilts])
    generation = EnsembleGeneration(
        amplitude_method="fast", spatial_method="diffeomorphic",
        max_energy_shift_mev=0., max_amplitude_shift_pct=10., n_samples=len(tilts),
        grid_partition_method="manual", manual_energy_ranges=((0., float(energy[-1])),),
        domain_splitting_strategy="fixed", correlation_strategy="random_group",
        variable_coupling="coupled", shared_grid_structure=True, freeze_origin=True,
    )
    block = SamplingBlock(0, len(tilts), np.array([[0., energy[-1]]]),
                          np.zeros((len(tilts), 1)))
    return SpectraEnsemble(energy, matrix, generation, np.full(len(tilts), len(energy)),
                           [block], reference=reference)


def _assert_physics_equal(actual, expected):
    assert actual.sample_index == expected.sample_index
    assert actual.metadata == expected.metadata
    for field in fields(actual.thermo):
        a, b = getattr(actual.thermo, field.name), getattr(expected.thermo, field.name)
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    for field in fields(actual.integ):
        a, b = getattr(actual.integ, field.name), getattr(expected.integ, field.name)
        if isinstance(a, pd.Series):
            pd.testing.assert_series_equal(a, b, check_exact=True)
            assert a.to_numpy().tobytes() == b.to_numpy().tobytes()
        else:
            assert a is None and b is None
    for field in fields(actual.diff):
        assert getattr(actual.diff, field.name) is None
        assert getattr(expected.diff, field.name) is None


@pytest.mark.parametrize("workers", [1, 2])
def test_live_pe_cache_blocks_exact_analyzer_parity(tmp_path, monkeypatch, workers):
    NC = pytest.importorskip("NCrystal")
    if NC.__version__ != "4.4.6":
        pytest.skip("NC-04 is restricted to NCrystal 4.4.6")
    if resolve_n_jobs(workers) != workers:
        pytest.skip("Requested worker allocation unavailable")
    from analyzer.runners.ncrystal_runner import NCrystalRunner
    from analyzer.parsers.ncrystal_parser import NCrystalParser

    source = Path(__file__).parents[1] / "fixtures" / "ncrystal_tsl_HinCH2.ncmat"
    ensemble = _control_ensemble(source, "H")
    indices = [0, 1, 2, 7, 3, 5, 6, 8, 4]
    flags = dict(calc_thermodynamics=True, calc_xs_total=True, calc_xs_inelastic=True,
                 calc_xs_elastic=True, calc_xs_absorption=True,
                 energy_grid=np.geomspace(1e-5, 10., 64))
    options = {"atom_label": "H"}
    clear = Mock(wraps=NC.clearCaches)
    if workers == 1:
        monkeypatch.setattr(NC, "clearCaches", clear)

    import analyzer.ensemble_analyzer as module
    original_dispatch = module.run_parallel
    dispatch = []

    def observe_dispatch(worker, calls, **kwargs):
        def observed():
            for args, kw in calls:
                dispatch.append((worker.__name__, len(args[0]) if worker is _isolated_block else 1))
                yield args, kw
        return original_dispatch(worker, observed(), **kwargs)

    monkeypatch.setattr(module, "run_parallel", observe_dispatch)

    def evaluate(window):
        runner = NCrystalRunner(str(source), 293.6, temp_dir=str(tmp_path))
        parser = NCrystalParser()
        prepared = runner.prepare_analysis_for_parser(options, flags, parser)
        assert runner.analysis_block_size(prepared, flags, parser) == 4
        analyzer = EnsembleAnalyzer(ensemble, runner, parser, sample_indices=indices)
        analyzer.compute(parallel=workers > 1, n_jobs=workers, max_in_flight=window,
                         runner_kwargs=options, parser_kwargs=flags)
        assert not runner.processor._analysis_cache_active
        assert not list(tmp_path.glob("pdos_*.ncmat"))
        assert [r.sample_index for r in analyzer.raw_results] == indices
        assert analyzer.reference_result.sample_index == -1
        return analyzer

    # Explicit sample window deliberately keeps the legacy per-sample policy.
    expected = evaluate(4)
    assert dispatch == [("_isolated_worker", 1)] * len(indices)
    dispatch.clear()
    if workers == 1:
        clear.reset_mock()
    actual = evaluate(None)
    assert dispatch == [("_isolated_block", 4), ("_isolated_block", 4), ("_isolated_block", 1)]
    if workers == 1:
        # Three blocks (4, 4, 1), two clears per block, plus independent reference.
        assert clear.call_count == 7
    for a, b in zip(actual.raw_results, expected.raw_results):
        _assert_physics_equal(a, b)
    _assert_physics_equal(actual.reference_result, expected.reference_result)
    for name, value in vars(actual).items():
        if isinstance(value, pd.DataFrame):
            pd.testing.assert_frame_equal(value, getattr(expected, name), check_exact=True)
    # A/B/A must not collapse distinct physical results or change identical ones.
    a, b, a_again = actual.raw_results[:3]
    assert a.integ.xs_total.to_numpy().tobytes() == a_again.integ.xs_total.to_numpy().tobytes()
    assert a.integ.xs_total.to_numpy().tobytes() != b.integ.xs_total.to_numpy().tobytes()


def test_builtin_block_eligibility_and_differential_exclusion():
    NC = pytest.importorskip("NCrystal")
    if NC.__version__ != "4.4.6":
        pytest.skip("NC-04 is restricted to NCrystal 4.4.6")
    from analyzer.runners.ncrystal_runner import NCrystalRunner
    from analyzer.parsers.ncrystal_parser import NCrystalParser

    fixtures = Path(__file__).parents[1] / "fixtures"
    parser = NCrystalParser()
    for filename, atom, expected in (("C_sg194_pyrolytic_graphite.ncmat", "C", 1),
                                     ("ncrystal_tsl_HinCH2.ncmat", "H", 4)):
        runner = NCrystalRunner(str(fixtures / filename), 293.6)
        options = runner.prepare_analysis_for_parser({"atom_label": atom}, {}, parser)
        assert runner.analysis_block_size(options, {}, parser) == expected
        for flag in ("calc_gn", "calc_sab", "calc_dsf", "calc_scattering_kernel",
                     "calc_angular_distribution", "calc_cosine_distribution",
                     "calc_energy_distribution", "calc_ratios"):
            assert runner.analysis_block_size(options, {flag: True}, parser) == 1
        assert runner.analysis_block_size({}, {}, parser) == 1
