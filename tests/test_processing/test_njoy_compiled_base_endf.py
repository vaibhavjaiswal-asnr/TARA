"""Reference neutron evaluation parsing and its opt-in compatibility boundary."""

from pathlib import Path
import sys
from unittest.mock import Mock

import pytest

from analyzer.runners import njoy_runner
from processing.backends import njoy_processor
from processing.backends.njoy_processor import NjoyProcessor


FIXTURES = Path(__file__).parents[1] / "fixtures"


def _mat_tree(mat):
    """Minimal mock return value of a full ENDF parse."""
    return {1: {451: {"MAT": mat}}}


@pytest.mark.parametrize("compiled", [False, True])
def test_read_mat_uses_full_tape_parser(monkeypatch, compiled):
    legacy = Mock()
    strict = Mock()
    legacy.return_value.parsefile.return_value = _mat_tree(625)
    strict.return_value.parsefile.return_value = _mat_tree(625)
    monkeypatch.setattr(njoy_processor, "EndfParserPy", legacy)
    monkeypatch.setattr(njoy_processor, "make_endf_parser", strict)
    assert NjoyProcessor._read_base_mat("base.endf", compiled=compiled) == 625
    chosen, unused = (strict, legacy) if compiled else (legacy, strict)
    chosen.assert_called_once_with()
    # No include/exclude filters: validation still parses the complete tape.
    chosen.return_value.parsefile.assert_called_once_with("base.endf")
    unused.assert_not_called()


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("tree", [{}, {1: {451: {"MAT": None}}},
                                  {1: {451: {"MAT": "invalid"}}}])
def test_invalid_mat_keeps_existing_error(monkeypatch, compiled, tree):
    factory = Mock()
    factory.return_value.parsefile.return_value = tree
    monkeypatch.setattr(njoy_processor, "EndfParserPy", factory)
    monkeypatch.setattr(njoy_processor, "make_endf_parser", factory)
    with pytest.raises(ValueError, match="missing a valid MAT value"):
        NjoyProcessor._read_base_mat("base.endf", compiled=compiled)


def test_compiled_parse_error_is_not_retried(monkeypatch):
    strict = Mock()
    strict.return_value.parsefile.side_effect = ValueError("bad control record")
    legacy = Mock()
    monkeypatch.setattr(njoy_processor, "make_endf_parser", strict)
    monkeypatch.setattr(njoy_processor, "EndfParserPy", legacy)
    with pytest.raises(ValueError, match="bad control record"):
        NjoyProcessor._read_base_mat("base.endf", compiled=True)
    strict.return_value.parsefile.assert_called_once_with("base.endf")
    legacy.assert_not_called()


def test_factory_python_fallback(monkeypatch):
    """A runtime without compiled support retains full Python parsing."""
    import endf_parserpy

    fallback = Mock()
    fallback.return_value.parsefile.return_value = _mat_tree(125)
    monkeypatch.setattr(endf_parserpy, "EndfParserCpp", None, raising=False)
    monkeypatch.setattr(endf_parserpy, "EndfParserPy", fallback)
    assert NjoyProcessor._read_base_mat("base.endf", compiled=True) == 125
    fallback.return_value.parsefile.assert_called_once_with("base.endf")


def test_no_reference_mat_cache(monkeypatch):
    """Independent constructions/reads never reuse an earlier MAT result."""
    parser = Mock()
    parser.parsefile.side_effect = [_mat_tree(625), _mat_tree(125), _mat_tree(625)]
    factory = Mock(return_value=parser)
    monkeypatch.setattr(njoy_processor, "make_endf_parser", factory)
    assert [NjoyProcessor._read_base_mat("same.endf", compiled=True)
            for _ in range(3)] == [625, 125, 625]
    assert factory.call_count == parser.parsefile.call_count == 3


@pytest.mark.parametrize("compiled", [False, True])
def test_runner_constructor_keeps_output_parser(monkeypatch, tmp_path, compiled):
    base = tmp_path / "base.endf"
    base.write_text("Mock reference evaluation\n")
    template = FIXTURES / "input_2.leapr"
    legacy = Mock()
    strict = Mock()
    legacy.return_value.parsefile.return_value = _mat_tree(625)
    strict.return_value.parsefile.return_value = _mat_tree(625)
    output = Mock()
    monkeypatch.setattr(njoy_processor, "EndfParserPy", legacy)
    monkeypatch.setattr(njoy_processor, "make_endf_parser", strict)
    monkeypatch.setattr(njoy_runner, "EndfParserPy", output)
    options = {"compiled_base_endf": True} if compiled else {}
    runner = njoy_runner.NjoyRunner(sys.executable, str(base), str(template),
                                   296.0, 12.0, temp_dir=str(tmp_path), **options)
    assert runner.processor.base_mat == 625
    assert runner.endf_parser is output.return_value
    chosen, unused = (strict, legacy) if compiled else (legacy, strict)
    chosen.return_value.parsefile.assert_called_once_with(str(base.resolve()))
    unused.assert_not_called()
    output.assert_called_once_with()


@pytest.mark.parametrize("filename", ["n_6-C-012g.jeff", "n_1-H-001g.jeff"])
def test_real_reference_evaluation_mat_equivalence(filename):
    """Compare complete reads on the actual graphite and hydrogen fixtures."""
    path = FIXTURES / filename
    assert path.is_file()
    legacy = NjoyProcessor._read_base_mat(str(path))
    assert legacy > 0
    assert NjoyProcessor._read_base_mat(str(path), compiled=True) == legacy
