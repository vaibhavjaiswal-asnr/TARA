"""Opt-in spectrum-only NJOY thermodynamics and its compatibility boundary."""

from contextlib import contextmanager
from dataclasses import astuple
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.constants import physical_constants

from analyzer.ensemble_analyzer import EnsembleAnalyzer, _isolated_worker
from analyzer.parsers.njoy_parser import NjoyParser
from analyzer.runners.njoy_runner import NjoyRunner
from core.data.input_pdos import PhononSpectra
from core.data.material_ensemble import MaterialEnsemble
from input_output.leapr.core import LeaprFile
from input_output.leapr.material_adapter import material_model_from_leapr
from processing.backends.njoy_processor import NjoyProcessor


FIXTURES = Path(__file__).parents[1] / "fixtures"
THERMO = {
    "calc_thermodynamics": True,
    "calc_xs_total": False,
    "calc_xs_inelastic": False,
    "calc_xs_elastic": False,
}
OPT_IN = {"skip_native_thermodynamics": True, "selective_endf": True}


@pytest.fixture(params=["graphite", "water"])
def setup(request, tmp_path, monkeypatch):
    """Use actual LEAPR templates and a synthetic native tape handoff."""
    water = request.param == "water"
    template_path = FIXTURES / ("tsl-HinH2O.leapr" if water else "input_2.leapr")
    template = LeaprFile.from_file(str(template_path))
    temperature = 295.0 if water else 296.0
    if water:
        reference = material_model_from_leapr(
            template, state="liquid", temperature=temperature,
            principal_label="H", secondary_label="O",
        )
        dynamics = reference.dynamics
        ensemble = MaterialEnsemble(
            reference, [dynamics.translation_weight * 1.05],
            [dynamics.translation_parameter * 0.9],
        )
        sample = ensemble[0]
        mass = reference.principal.mass_ratio * physical_constants["neutron mass in u"][0]
    else:
        reference = sample = PhononSpectra(template.pdos)
        ensemble = None
        mass = 12.0
    base = tmp_path / "base.endf"
    base.write_text("Synthetic base used only for the mocked execution test.\n")
    monkeypatch.setattr(NjoyProcessor, "_read_base_mat", staticmethod(lambda _: 125 if water else 625))
    runner = NjoyRunner(sys.executable, str(base), str(template_path), temperature, mass,
                        temp_dir=str(tmp_path))
    decks = []

    @contextmanager
    def fake_execute(self, deck, input_tapes):
        decks.append(deck)
        assert Path(input_tapes["tape20"]).is_file()
        yield SimpleNamespace(tape_path=lambda name: tmp_path / name,
                              has_tape=lambda name: name == "tape26", stdout_text="mock")

    monkeypatch.setattr(NjoyProcessor, "execute", fake_execute)
    parse = Mock(side_effect=lambda path, **kwargs: {7: {}} if Path(path).name == "tape24" else {3: {}})
    monkeypatch.setattr(runner.endf_parser, "parsefile", parse)
    return runner, sample, reference, ensemble, decks, parse


def test_thermo_only_exact_results_and_no_execution(setup):
    runner, sample, reference, _, decks, parse = setup
    parser = NjoyParser()
    options = runner.prepare_analysis({"selective_endf": True}, THERMO)
    for index, spectrum in [(0, sample), (-1, reference)]:
        before = len(decks)
        baseline = _isolated_worker(index, spectrum, runner, parser, options, THERMO)
        assert len(decks) == before + 1
        parsed = parse.call_count
        prepared = runner.prepare_analysis_for_parser(OPT_IN, THERMO, parser)
        assert prepared["_njoy_prepare_only"] is True
        optimized = _isolated_worker(index, spectrum, runner, parser, prepared, THERMO)
        assert len(decks) == before + 1 and parse.call_count == parsed
        assert baseline.sample_index == optimized.sample_index == index
        original = np.asarray(astuple(baseline.thermo), dtype=np.float64)
        result = np.asarray(astuple(optimized.thermo), dtype=np.float64)
        assert original.shape == (10,) and np.all(np.isfinite(original))
        assert original.tobytes() == result.tobytes()
        assert baseline.diff == optimized.diff and baseline.integ == optimized.integ
        assert baseline.metadata is None
        assert optimized.metadata == {
            "njoy_native_executed": False, "thermodynamics_source": "sampled_vdos",
        }
        engine = runner.execute(index, spectrum, **prepared)
        assert engine.native_execution is False
        assert engine.leapr_tree is engine.thermr_tree is engine.njoy_output_text is None
        assert len(decks) == before + 1 and parse.call_count == parsed


def test_direct_execute_retains_native_path(setup):
    runner, sample, _, _, decks, _ = setup
    assert runner.execute(0, sample, **OPT_IN).native_execution is True
    assert len(decks) == 1


@pytest.mark.parametrize("extra", [
    {"calc_xs_total": True}, {"calc_xs_inelastic": True}, {"calc_xs_elastic": True},
    {"calc_sab": True}, {"calc_dsf": True}, {"calc_scattering_kernel": True},
    {"calc_angular_distribution": True}, {"calc_cosine_distribution": True},
    {"calc_energy_distribution": True}, {"calc_ratios": True},
    {"calc_thermodynamics": False}, {"calc_future_observable": True},
])
def test_other_requests_keep_original_execution(extra):
    runner = NjoyRunner.__new__(NjoyRunner)
    runner.processor = NjoyProcessor.__new__(NjoyProcessor)
    options = runner.prepare_analysis_for_parser(OPT_IN, {**THERMO, **extra}, NjoyParser())
    assert "_njoy_prepare_only" not in options


def test_missing_cross_section_flags_keep_default():
    runner = NjoyRunner.__new__(NjoyRunner)
    runner.processor = NjoyProcessor.__new__(NjoyProcessor)
    options = runner.prepare_analysis_for_parser(OPT_IN, {}, NjoyParser())
    assert "_njoy_prepare_only" not in options


def test_custom_parser_and_runner_keep_original_execution():
    class CustomParser(NjoyParser):
        pass

    class CustomRunner(NjoyRunner):
        pass

    for runner, parser in [(NjoyRunner.__new__(NjoyRunner), CustomParser()),
                           (CustomRunner.__new__(CustomRunner), NjoyParser())]:
        runner.processor = NjoyProcessor.__new__(NjoyProcessor)
        options = runner.prepare_analysis_for_parser(OPT_IN, THERMO, parser)
        assert "_njoy_prepare_only" not in options


def test_prepared_options_cannot_leak_into_new_request():
    runner = NjoyRunner.__new__(NjoyRunner)
    runner.processor = NjoyProcessor.__new__(NjoyProcessor)
    parser = NjoyParser()
    options = runner.prepare_analysis_for_parser(OPT_IN, THERMO, parser)
    assert options["_njoy_prepare_only"] is True
    updated = runner.prepare_analysis_for_parser(options, {**THERMO, "calc_sab": True}, parser)
    assert "_njoy_prepare_only" not in updated
    assert options["_njoy_prepare_only"] is True


def test_prepare_only_preserves_missing_base_failure(setup):
    runner, sample, _, _, decks, _ = setup
    Path(runner.base_endf_file).unlink()
    with pytest.raises(FileNotFoundError):
        runner.execute(0, sample, **runner.prepare_analysis_for_parser(OPT_IN, THERMO, NjoyParser()))
    assert decks == []


@pytest.mark.parametrize("setup", ["water"], indirect=True)
def test_water_temperature_validation_and_reference_metadata(setup):
    runner, _, _, ensemble, decks, _ = setup
    runner.temperature += 1.0
    with pytest.raises(ValueError):
        runner.execute(0, ensemble[0], **runner.prepare_analysis_for_parser(OPT_IN, THERMO, NjoyParser()))
    runner.temperature -= 1.0
    analyzer = EnsembleAnalyzer(ensemble, runner, NjoyParser())
    analyzer.compute(parallel=False, runner_kwargs=OPT_IN, parser_kwargs=THERMO, retain_raw=False)
    assert analyzer.raw_results == []
    assert analyzer.reference_result.sample_index == -1
    assert analyzer.reference_result.metadata["njoy_native_executed"] is False
    assert analyzer._sample_metadata[0]["njoy_native_executed"] is False
    assert decks == []
