"""Compiled MF7 dispatch and compatibility; no native NJOY is mocked as proof of parity."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from analyzer.runners import njoy_runner as module
from analyzer.runners.njoy_runner import NjoyRunner


MF7 = ((7, 2), (7, 4))
MT2 = ((7, 2),)
TREE = {1: {451: {"MAT": 30}}, 7: {2: {"LTHR": 1}, 4: {"LASYM": 0}, 9: ["raw"]}}
SELECTED = {7: {2: TREE[7][2], 4: TREE[7][4]}}


@pytest.fixture
def setup(monkeypatch, tmp_path):
    processor = SimpleNamespace(base_endf_file="base", base_leapr_file="template",
                                njoy_exec="njoy", temp_dir=tmp_path)
    monkeypatch.setattr(module, "NjoyProcessor", Mock(return_value=processor))
    compiled = Mock()
    compiled.parsefile.return_value = TREE
    factory = Mock(return_value=compiled)
    monkeypatch.setattr(module, "make_endf_parser", factory)

    def build(**kwargs):
        runner = NjoyRunner("njoy", "base", "template", 296.0, 12.0, **kwargs)
        runner.endf_parser = Mock()
        runner.endf_parser.parsefile.return_value = TREE
        return runner

    return build, compiled, factory, processor


def test_default_uses_original_selective_parser(setup):
    build, compiled, factory, _ = setup
    runner = build()
    assert runner._parse_leapr_tape("tape24", MF7) == SELECTED
    runner.endf_parser.parsefile.assert_called_once_with("tape24", include=MF7)
    factory.assert_not_called()
    compiled.parsefile.assert_not_called()


def test_compiled_full_decode_and_filter(setup):
    build, compiled, factory, _ = setup
    runner = build(compiled_mf7_output=True)
    assert runner._parse_leapr_tape("tape24", MF7) == SELECTED
    compiled.parsefile.assert_called_once_with("tape24")
    factory.assert_called_once_with()
    runner.endf_parser.parsefile.assert_not_called()
    assert list(TREE[7]) == [2, 4, 9]


@pytest.mark.parametrize("sections", [None, MT2, ((7, 4),), ()])
def test_other_selection_stays_python(setup, sections):
    build, compiled, _, _ = setup
    runner = build(compiled_mf7_output=True)
    expected = TREE if sections is None else {7: {mt: TREE[7][mt] for _, mt in sections}}
    assert runner._parse_leapr_tape("tape24", sections) == expected
    options = {} if sections is None else {"include": sections}
    runner.endf_parser.parsefile.assert_called_once_with("tape24", **options)
    compiled.parsefile.assert_not_called()


@pytest.mark.parametrize("tree, expected", [({7: {4: {"LASYM": 0}}}, {7: {4: {"LASYM": 0}}}),
                                             ({1: {}}, {7: {}})])
def test_absent_sections_preserve_legacy_contract(setup, tree, expected):
    build, compiled, _, _ = setup
    runner = build(compiled_mf7_output=True)
    compiled.parsefile.return_value = tree
    assert runner._parse_leapr_tape("tape24", MF7) == expected


def test_factory_fallback_keeps_selective_python(setup):
    build, _, factory, _ = setup
    factory.return_value = module.EndfParserPy()
    runner = build(compiled_mf7_output=True)
    assert runner._mf7_parser is None
    assert runner._parse_leapr_tape("tape24", MF7) == SELECTED
    runner.endf_parser.parsefile.assert_called_once_with("tape24", include=MF7)


def test_strict_failure_is_not_retried(setup):
    build, compiled, _, _ = setup
    runner = build(compiled_mf7_output=True)
    compiled.parsefile.side_effect = RuntimeError("Invalid MAT")
    with pytest.raises(RuntimeError, match="Invalid MAT"):
        runner._parse_leapr_tape("tape24", MF7)
    runner.endf_parser.parsefile.assert_not_called()


def test_legacy_runner_without_compiled_attribute(setup):
    build, compiled, _, _ = setup
    runner = build()
    del runner._mf7_parser
    assert runner._parse_leapr_tape("tape24", MF7) == SELECTED
    compiled.parsefile.assert_not_called()


@pytest.mark.parametrize("mode", ["full", "leapr", "thermo"])
def test_native_handoff_dispatch(setup, mode):
    build, compiled, _, processor = setup
    runner = build(compiled_mf7_output=True)
    spectrum = SimpleNamespace(energy_grid=[0., 1.], density_values=[0., 1.])
    closed = []

    @contextmanager
    def execute(sample, **options):
        try:
            if mode == "thermo":
                assert options["_prepare_only"] is True
                yield None
            else:
                yield SimpleNamespace(tape_path=lambda name: name,
                                      has_tape=lambda name: mode == "full" and name == "tape26",
                                      stdout_text="mock native stdout")
        finally:
            closed.append(True)

    processor.execute_analysis = execute
    result = runner.execute(0, spectrum, _leapr_sections=MF7,
                            _njoy_prepare_only=mode == "thermo", _njoy_leapr_only=mode == "leapr")
    assert closed == [True]
    if mode == "thermo":
        compiled.parsefile.assert_not_called()
        runner.endf_parser.parsefile.assert_not_called()
        assert result.native_execution is False and result.leapr_tree is None
    else:
        compiled.parsefile.assert_called_once_with("tape24")
        assert result.leapr_tree == SELECTED
        assert result.leapr_only is (mode == "leapr")
        if mode == "full":
            runner.endf_parser.parsefile.assert_called_once_with("tape26", include=[3])
        else:
            runner.endf_parser.parsefile.assert_not_called()
            assert result.thermr_tree is None
