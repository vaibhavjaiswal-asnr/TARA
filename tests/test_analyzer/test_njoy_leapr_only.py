"""Compatibility and deck handoff tests for the opt-in LEAPR-only policy."""

from contextlib import contextmanager
from dataclasses import astuple
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from scipy.constants import physical_constants

from analyzer.parsers.njoy_parser import NjoyParser
from analyzer.runners.njoy_runner import NjoyRunner
from core.data.input_pdos import PhononSpectra
from core.data.material_ensemble import MaterialEnsemble
from input_output.leapr.core import LeaprFile
from input_output.leapr.material_adapter import material_model_from_leapr
from processing.backends.njoy_processor import NjoyProcessor


FIXTURES = Path(__file__).parents[1] / "fixtures"
NO_XS = {"calc_xs_total": False, "calc_xs_inelastic": False, "calc_xs_elastic": False}
SAB = {**NO_XS, "calc_sab": True}
OPT_IN = {"selective_endf": True, "leapr_only_analysis": True}
MF7_FLAGS = (
    "calc_sab", "calc_dsf", "calc_scattering_kernel", "calc_angular_distribution",
    "calc_cosine_distribution", "calc_energy_distribution", "calc_ratios",
)


def policy_runner():
    runner = NjoyRunner.__new__(NjoyRunner)
    runner.processor = NjoyProcessor.__new__(NjoyProcessor)
    return runner


@pytest.mark.parametrize("flag", MF7_FLAGS)
@pytest.mark.parametrize("thermo", [True, False])
def test_known_mf7_requests_select_leapr(flag, thermo):
    options = policy_runner().prepare_analysis_for_parser(
        OPT_IN, {**NO_XS, flag: True, "calc_thermodynamics": thermo}, NjoyParser(),
    )
    assert options["_njoy_leapr_only"] is True
    assert options["_leapr_sections"] == ((7, 2), (7, 4))


@pytest.mark.parametrize("options,flags", [
    ({}, SAB), (OPT_IN, {"calc_sab": True}),
    (OPT_IN, {**SAB, "calc_xs_total": True}),
    (OPT_IN, {**SAB, "calc_xs_inelastic": True}),
    (OPT_IN, {**SAB, "calc_xs_elastic": True}),
    (OPT_IN, {**SAB, "calc_future_observable": True}),
    (OPT_IN, {**NO_XS, "calc_thermodynamics": True}),
    (OPT_IN, {**NO_XS, "calc_sab": 1}),
])
def test_unapproved_requests_keep_full_chain(options, flags):
    result = policy_runner().prepare_analysis_for_parser(options, flags, NjoyParser())
    assert "_njoy_leapr_only" not in result


def test_custom_adapters_and_stale_options():
    class CustomRunner(NjoyRunner):
        pass

    class CustomParser(NjoyParser):
        pass

    runner = policy_runner()
    options = runner.prepare_analysis_for_parser(OPT_IN, SAB, NjoyParser())
    assert options["_njoy_leapr_only"] is True
    assert "_njoy_leapr_only" not in runner.prepare_analysis_for_parser(options, SAB, CustomParser())
    custom = CustomRunner.__new__(CustomRunner)
    custom.processor = runner.processor
    assert "_njoy_leapr_only" not in custom.prepare_analysis_for_parser(options, SAB, NjoyParser())
    assert "_njoy_leapr_only" not in runner.prepare_analysis_for_parser(options, {}, NjoyParser())
    assert options["_njoy_leapr_only"] is True


def test_njoy01_policy_is_independent():
    runner = policy_runner()
    options = {**OPT_IN, "skip_native_thermodynamics": True}
    thermo = runner.prepare_analysis_for_parser(options, NO_XS, NjoyParser())
    assert thermo["_njoy_prepare_only"] is True
    assert "_njoy_leapr_only" not in thermo
    leapr = runner.prepare_analysis_for_parser(thermo, SAB, NjoyParser())
    assert leapr["_njoy_leapr_only"] is True
    assert "_njoy_prepare_only" not in leapr


@pytest.fixture(params=["graphite", "water"])
def setup(request, tmp_path, monkeypatch):
    """Use the real material serializer, mocking only native execution and output."""
    water = request.param == "water"
    template_path = FIXTURES / ("tsl-HinH2O.leapr" if water else "input_2.leapr")
    template = LeaprFile.from_file(str(template_path))
    temperature = 295.0 if water else 296.0
    if water:
        reference = material_model_from_leapr(
            template, state="liquid", temperature=temperature,
            principal_label="H", secondary_label="O",
        )
        d = reference.dynamics
        sample = MaterialEnsemble(reference, [d.translation_weight * 1.05],
                                  [d.translation_parameter * 0.9])[0]
        mass = reference.principal.mass_ratio * physical_constants["neutron mass in u"][0]
    else:
        reference = sample = PhononSpectra(template.pdos)
        mass = 12.0
    base = tmp_path / "base.endf"
    base.write_text("Synthetic base for the mocked execution test.\n")
    monkeypatch.setattr(NjoyProcessor, "_read_base_mat", staticmethod(lambda _: 125 if water else 625))
    runner = NjoyRunner(sys.executable, str(base), str(template_path), temperature, mass,
                        temp_dir=str(tmp_path))
    calls = []

    @contextmanager
    def fake_execute(self, deck, input_tapes=None):
        calls.append((deck, input_tapes))
        full = input_tapes is not None
        if full:
            assert Path(input_tapes["tape20"]).is_file()
        yield SimpleNamespace(tape_path=lambda name: tmp_path / name,
                              has_tape=lambda name: full and name == "tape26", stdout_text="mock")

    mf7 = {"LASYM": 0, "LLN": 0, "beta": {0: 0., 1: 1., 2: 2.},
           "S_table": {i: {"alpha": [0., 2.], "S": [1. / (i + 1), 2. / (i + 1)]}
                       for i in range(3)}}
    monkeypatch.setattr(NjoyProcessor, "execute", fake_execute)
    parse = Mock(side_effect=lambda path, **kwargs: {7: {4: mf7}} if Path(path).name == "tape24" else {3: {}})
    monkeypatch.setattr(runner.endf_parser, "parsefile", parse)
    return runner, sample, reference, calls, parse


def test_same_leapr_module_and_scientific_results(setup):
    runner, sample, reference, calls, parse = setup
    parser = NjoyParser()
    full = runner.prepare_analysis({"selective_endf": True}, SAB)
    lean = runner.prepare_analysis_for_parser(OPT_IN, SAB, parser)
    for index, spectrum in [(0, sample), (-1, reference)]:
        original = runner.execute(index, spectrum, **full)
        count = parse.call_count
        reduced = runner.execute(index, spectrum, **lean)
        assert parse.call_count == count + 1
        assert Path(parse.call_args.args[0]).name == "tape24"
        assert reduced.leapr_only and reduced.native_execution and reduced.thermr_tree is None
        before, after = calls[-2:]
        assert before[1] is not None and after[1] is None
        lines = before[0].splitlines()
        start = next(i for i, line in enumerate(lines) if line.strip().lower() == "leapr")
        end = next(i for i, line in enumerate(lines) if line.strip().lower() == "thermr")
        assert after[0].splitlines() == lines[start:end] + ["stop"]
        a, b = parser.parse(index, original, **SAB), parser.parse(index, reduced, **SAB)
        assert a.sample_index == b.sample_index == index
        pd.testing.assert_frame_equal(a.diff.sab, b.diff.sab, check_exact=True)
        assert np.asarray(astuple(a.thermo)).tobytes() == np.asarray(astuple(b.thermo)).tobytes()
        assert a.integ == b.integ
        assert a.metadata is None
        assert b.metadata == {"njoy_native_executed": True, "njoy_thermr_executed": False}


def test_unprepared_direct_execution_is_full(setup):
    runner, sample, _, calls, _ = setup
    result = runner.execute(0, sample, **OPT_IN)
    assert not result.leapr_only and calls[-1][1] is not None


def test_leapr_only_preserves_missing_base_failure(setup):
    runner, sample, _, calls, _ = setup
    Path(runner.base_endf_file).unlink()
    options = runner.prepare_analysis_for_parser(OPT_IN, SAB, NjoyParser())
    with pytest.raises(FileNotFoundError):
        runner.execute(0, sample, **options)
    assert not calls


def test_native_failure_is_not_swallowed(setup, monkeypatch):
    runner, sample, _, _, _ = setup
    def fail(*args, **kwargs):
        raise RuntimeError("native failure")
    monkeypatch.setattr(runner.processor, "execute", fail)
    options = runner.prepare_analysis_for_parser(OPT_IN, SAB, NjoyParser())
    with pytest.raises(RuntimeError, match="native failure"):
        runner.execute(0, sample, **options)
