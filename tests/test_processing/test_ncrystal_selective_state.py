"""Selective solid state contracts, independent of native kernel timings."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.constants import physical_constants

NC = pytest.importorskip("NCrystal")
from NCrystal.constants import const_neutron_mass_amu
import NCrystal.cfgstr
import NCrystal.misc
from processing.backends import ncrystal_processor as backend
from processing.backends.ncrystal_processor import NcrystalProcessor, SolidAnalysisOptions


@pytest.mark.parametrize("mode", ["legacy", "direct", "thermo", "absorption", "elastic", "inelastic"])
def test_native_initialization_requirements(tmp_path, monkeypatch, mode):
    """Skip unrequested handles and retain the precise legacy mass conversion."""
    processor = NcrystalProcessor(temp_dir=str(tmp_path))
    processor.temperature = 293.6123
    path = tmp_path / "sample.ncmat"
    path.write_text("NCMAT")
    energy = np.array([0.01, 0.02])
    density = np.array([1.0, 0.0])
    spectrum = SimpleNamespace(energy_grid=energy, density_values=density)
    prepare = Mock(return_value=(str(path), "C", energy, density))
    monkeypatch.setattr(processor, "prepare_sample_material", prepare)
    info = object()
    target = Mock()
    target.atomData.averageMassAMU.return_value = 12.0107
    target.analyseVDOS.return_value = {"teff": 500.0}
    monkeypatch.setattr(NC, "__version__", "4.4.6")
    monkeypatch.setattr(processor, "_direct_analysis_target", Mock(return_value=target))
    create_info = Mock(return_value=info)
    create_scatter = Mock(return_value=object())
    create_absorption = Mock(return_value=object())
    load = Mock(return_value=object())
    nuclear = Mock(return_value=SimpleNamespace(elements={
        "C": SimpleNamespace(_awr=12.0107 / const_neutron_mass_amu),
    }))
    existing = Mock(side_effect=lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(NC, "createInfo", create_info)
    monkeypatch.setattr(NC, "createScatter", create_scatter)
    monkeypatch.setattr(NC, "createAbsorption", create_absorption)
    monkeypatch.setattr(NC, "load", load)
    monkeypatch.setattr(NC.LoadedMaterial, "fromExistingObjects", existing)
    monkeypatch.setattr(backend, "NuclearData", nuclear)
    source = Mock()
    source.return_value.load.side_effect = lambda *a, **kw: SimpleNamespace(scatter=object())
    monkeypatch.setattr(NCrystal.misc, "MaterialSource", source)

    options = None if mode == "legacy" else SolidAnalysisOptions(
        selective=mode != "direct", thermodynamics=mode == "thermo",
        total=False, absorption=mode == "absorption", elastic=mode == "elastic",
        inelastic=mode == "inelastic",
    )
    state = processor.create_analysis_state(
        0, spectrum, "C", load_scattering_components=True, analysis_options=options,
    )
    try:
        assert state.mass_amu == (12.0107 / const_neutron_mass_amu) * physical_constants["neutron mass in u"][0]
        np.testing.assert_array_equal(state.backend_energy_grid, energy)
        np.testing.assert_array_equal(state.backend_pdos, density)
        assert nuclear.call_count == int(mode == "legacy")
        assert (state.nuc_data is not None) == (mode == "legacy")
        assert create_info.call_count == int(mode != "legacy")
        assert load.call_count == int(mode in ("legacy", "direct"))
        assert target.analyseVDOS.call_count == int(mode in ("direct", "thermo"))
        assert state.effective_temperature == (500.0 if mode in ("direct", "thermo") else None)
        create_scatter.assert_not_called()
        assert create_absorption.call_count == int(mode == "absorption")
        expected = {
            "legacy": ["inelas", "coh_elas", "incoh_elas"],
            "direct": ["inelas", "coh_elas", "incoh_elas"],
            "inelastic": ["inelas"], "elastic": ["coh_elas", "incoh_elas"],
        }.get(mode, [])
        assert [c.args[0] for c in source.return_value.load.call_args_list] == [f"comp={c}" for c in expected]
        assert (state.scatter_inelastic is not None) == ("inelas" in expected)
        assert (state.scatter_coherent_elastic is not None) == ("coh_elas" in expected)
        assert (state.scatter_incoherent_elastic is not None) == ("incoh_elas" in expected)
    finally:
        processor.cleanup_analysis_file(state.filepath)
    assert not path.exists()


@pytest.mark.parametrize("reason", ["other_version", "isolation", "unsupported", "native_failure"])
def test_legacy_fallback_and_cleanup(tmp_path, monkeypatch, reason):
    """Unsupported cases keep legacy validation; native errors are not swallowed."""
    processor = NcrystalProcessor(temp_dir=str(tmp_path))
    processor.temperature = 300.0
    path = tmp_path / "sample.ncmat"
    path.write_text("NCMAT")
    energy = np.array([0.01, 0.02])
    spectrum = SimpleNamespace(energy_grid=energy, density_values=energy)
    monkeypatch.setattr(processor, "prepare_sample_material", Mock(return_value=(str(path), "C", energy, energy)))
    monkeypatch.setattr(NC, "__version__", "4.4.5" if reason == "other_version" else "4.4.6")
    if reason == "isolation":
        processor.active_species = frozenset({"C"})
    create_info = Mock(return_value=object())
    if reason == "native_failure":
        create_info.side_effect = RuntimeError("native info failed")
    monkeypatch.setattr(NC, "createInfo", create_info)
    monkeypatch.setattr(processor, "_direct_analysis_target", Mock(return_value=None))
    monkeypatch.setattr(NC, "load", Mock(return_value=object()))
    nuclear = Mock(side_effect=ValueError("legacy validation failed"))
    monkeypatch.setattr(backend, "NuclearData", nuclear)
    if reason == "native_failure":
        with pytest.raises(RuntimeError, match="native info failed"):
            processor.create_analysis_state(0, spectrum, "C", analysis_options=SolidAnalysisOptions())
        nuclear.assert_not_called()
    else:
        with pytest.raises(ValueError, match="legacy validation failed"):
            processor.create_analysis_state(0, spectrum, "C", analysis_options=SolidAnalysisOptions())
        nuclear.assert_called_once()
    assert create_info.call_count == int(reason in ("unsupported", "native_failure"))
    assert not path.exists()


@pytest.mark.parametrize("case", ["valid", "isotope", "duplicate", "other_dynamics", "special_cfg", "missing_target", "multiphase", "zero_xs"])
def test_direct_material_eligibility(monkeypatch, case):
    """Do not reinterpret unsupported material configurations as valid VDOS."""
    class Vdos:
        def __init__(self, atom):
            self.atomData = atom

    atom = Mock()
    atom.isNaturalElement.return_value = case != "isotope"
    atom.scatteringXS.return_value = 0.0 if case == "zero_xs" else 5.0
    atom.elementName.return_value = "C"
    di = Vdos(atom)
    info = Mock()
    info.isSinglePhase.return_value = case != "multiphase"
    info.composition = [(1., atom)] if case != "duplicate" else [(0.5, atom), (0.5, atom)]
    info.dyninfos = [object()] if case == "other_dynamics" else [di]
    monkeypatch.setattr(NC, "Info", SimpleNamespace(DI_VDOS=Vdos, DI_VDOSDebye=type("Debye", (), {})))
    cfg = "file.ncmat;temp=300;inelas=0" if case == "special_cfg" else "file.ncmat;temp=300"
    monkeypatch.setattr(NCrystal.cfgstr, "normaliseCfg", Mock(return_value=cfg))
    target = NcrystalProcessor._direct_analysis_target(cfg, info, "H" if case == "missing_target" else "C")
    assert target is (di if case == "valid" else None)
