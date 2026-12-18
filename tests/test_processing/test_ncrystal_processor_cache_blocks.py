"""Bounded solid Analyzer cache ownership and compatibility controls."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

NC = pytest.importorskip("NCrystal")
from processing.backends.ncrystal_processor import NcrystalProcessor


@pytest.mark.parametrize("fail", [False, True])
def test_cache_block_clears_on_entry_and_exit(monkeypatch, fail):
    processor = NcrystalProcessor()
    clear = Mock()
    monkeypatch.setattr(NC, "clearCaches", clear)

    def evaluate():
        with processor.analysis_cache_block():
            assert processor._analysis_cache_active
            clear.assert_called_once_with()
            with pytest.raises(RuntimeError, match="Nested"):
                with processor.analysis_cache_block():
                    pass
            if fail:
                raise ValueError("sample failed")

    if fail:
        with pytest.raises(ValueError, match="sample failed"):
            evaluate()
    else:
        evaluate()
    assert not processor._analysis_cache_active
    assert clear.call_count == 2


def test_cache_retention_does_not_change_default_material_write(tmp_path, monkeypatch):
    processor = NcrystalProcessor(temp_dir=str(tmp_path))
    clear = Mock()
    monkeypatch.setattr(NC, "clearCaches", clear)
    composer = Mock()
    composer.write.side_effect = lambda path: Path(path).write_text("NCMAT")
    path = tmp_path / "sample.ncmat"
    with processor.analysis_cache_block():
        processor._write_analysis_material(composer, path, "H", retain_native_cache=True)
        clear.assert_called_once_with()
        # Export/standalone calls still clear even inside an Analyzer block.
        processor._write_analysis_material(composer, path, "H")
        assert clear.call_count == 2
    assert clear.call_count == 3
    processor._write_analysis_material(composer, path, "H")
    assert clear.call_count == 4


@pytest.mark.parametrize("case", ["eligible", "mono", "isolation", "version", "legacy", "failure", "no_target"])
def test_cache_eligibility_is_conservative(monkeypatch, case):
    processor = NcrystalProcessor()
    processor.base_ncmat_file = "template.ncmat"
    processor.temperature = 293.6
    processor._base_composer = Mock()
    processor._base_composer.get_labels.return_value = ["H"] if case == "mono" else ["H", "C"]
    if case == "isolation":
        processor.active_species = {"H"}
    monkeypatch.setattr(NC, "__version__", "4.4.5" if case == "version" else "4.4.6")
    info = SimpleNamespace(dyninfos=[object(), object()])
    create = Mock(return_value=info)
    if case == "failure":
        create.side_effect = RuntimeError("eligibility probe failed")
    monkeypatch.setattr(NC, "createInfo", create)
    monkeypatch.setattr(processor, "_direct_analysis_target", Mock(return_value=None if case == "legacy" else object()))
    assert processor.supports_analysis_cache(None if case == "no_target" else "H") == (case == "eligible")
    if case in ("mono", "isolation", "version", "no_target"):
        create.assert_not_called()


def test_live_same_path_vdos_replacement_is_not_stale(tmp_path):
    """Native content identity, independent of TARA's unique temporary paths."""
    if NC.__version__ != "4.4.6":
        pytest.skip("NC-04 is restricted to NCrystal 4.4.6")
    import numpy as np
    from core.data.input_pdos import PhononSpectra
    from input_output.ncrystal.core import NCrystalFile

    source = Path(__file__).parents[1] / "fixtures" / "ncrystal_tsl_HinCH2.ncmat"
    raw = NCrystalFile.from_file(str(source)).pdos_for_atom("H")
    spectra = [PhononSpectra(raw), PhononSpectra(raw * (1. + .05 * raw.index / raw.index[-1]))]
    processor = NcrystalProcessor(str(source), 293.6, temp_dir=str(tmp_path))
    paths = [Path(processor.prepare_sample_material(i, spectrum, "H")[0])
             for i, spectrum in enumerate(spectra)]
    energies = np.geomspace(1e-5, 10., 64)

    def cross_sections(path):
        scatter = NC.createScatter(f"{path};temp=293.6K")
        return np.asarray(scatter.crossSectionIsotropic(energies)).tobytes()

    try:
        cold = []
        for path in paths:
            NC.clearCaches()
            cold.append(cross_sections(path))
        assert cold[0] != cold[1]
        same = tmp_path / "same.ncmat"
        with processor.analysis_cache_block():
            for i in (0, 1, 0):
                same.write_bytes(paths[i].read_bytes())
                assert cross_sections(same) == cold[i]
    finally:
        for path in paths:
            processor.cleanup_analysis_file(str(path))
