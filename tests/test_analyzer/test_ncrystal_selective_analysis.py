"""Solid Analyzer native state selection and exact native observable parity."""
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

NC = pytest.importorskip("NCrystal")
from analyzer.runners.ncrystal_runner import NCrystalRunner
from analyzer.parsers.ncrystal_parser import NCrystalParser
from core.data.input_pdos import PhononSpectra
from input_output.ncrystal.core import NCrystalFile


@pytest.mark.parametrize("mode", ["legacy", "direct", "selective"])
def test_prepare_analysis_respects_consumer_and_flags(mode):
    runner = NCrystalRunner.__new__(NCrystalRunner)
    runner.is_liquid = False
    class CustomParser(NCrystalParser):
        pass

    assert runner.prepare_analysis_for_parser({}, {}, CustomParser()) == {}
    assert runner.prepare_analysis({}, {}) == {}
    defaults = runner.prepare_analysis_for_parser({}, {}, NCrystalParser())["_solid_analysis_options"]
    assert defaults.selective and defaults.thermodynamics and defaults.total
    assert defaults.inelastic and defaults.elastic and not defaults.absorption
    requested = dict(calc_thermodynamics=False, calc_xs_total=False,
                     calc_xs_inelastic=False, calc_xs_elastic=False,
                     calc_xs_absorption=True)
    explicit = {"solid_analysis_mode": mode, "atom_label": "C"}
    options = runner.prepare_analysis_for_parser(explicit, requested, NCrystalParser())
    assert explicit == {"solid_analysis_mode": mode, "atom_label": "C"}
    if mode == "legacy":
        assert "_solid_analysis_options" not in options
    else:
        native = options["_solid_analysis_options"]
        assert native.selective == (mode == "selective")
        assert native.absorption
        assert not any((native.thermodynamics, native.total, native.inelastic, native.elastic))


def test_invalid_mode_is_rejected():
    runner = NCrystalRunner.__new__(NCrystalRunner)
    runner.is_liquid = False
    with pytest.raises(ValueError, match="solid_analysis_mode"):
        runner.prepare_analysis({"solid_analysis_mode": "unknown"}, {})


@pytest.mark.integration
@pytest.mark.skipif(NC.__version__ != "4.4.6", reason="NC-02 native path audited for NCrystal 4.4.6")
@pytest.mark.parametrize("fixture,label", [("C_sg194_pyrolytic_graphite.ncmat", "C"), ("ncrystal_tsl_HinCH2.ncmat", "H")])
@pytest.mark.parametrize("thermo_only", [True, False])
def test_native_selective_analysis_exact_parity(tmp_path, fixture, label, thermo_only):
    """Use the real native implementation and require exact output equality."""
    source = Path(__file__).resolve().parents[1] / "fixtures" / fixture
    spectrum = PhononSpectra(NCrystalFile.from_file(str(source)).pdos_for_atom(label))
    runner = NCrystalRunner(str(source), 293.6123, temp_dir=str(tmp_path))
    parser = NCrystalParser()
    flags = dict(calc_thermodynamics=True, calc_xs_total=not thermo_only,
                 calc_xs_inelastic=not thermo_only, calc_xs_elastic=not thermo_only,
                 calc_xs_absorption=not thermo_only, energy_grid=np.geomspace(1e-5, 1., 32))
    results = []
    masses = []
    for mode in ("legacy", "direct", "selective"):
        options = runner.prepare_analysis_for_parser(
            {"atom_label": label, "solid_analysis_mode": mode}, flags, parser,
        )
        state = runner.execute(-1, spectrum, **options)
        try:
            assert (state.nuc_data is None) == (mode != "legacy"), "Unexpected legacy fallback"
            if mode == "selective" and thermo_only:
                assert state.mat.scatter is None and state.mat.absorption is None
                assert state.scatter_inelastic is None
                assert state.scatter_coherent_elastic is None
                assert state.scatter_incoherent_elastic is None
            masses.append(state.mass_amu)
            results.append(parser.parse(-1, state, **flags))
        finally:
            runner.cleanup(state)
    assert masses[0] == masses[1] == masses[2]
    baseline = results[0]
    for result in results[1:]:
        assert result.sample_index == baseline.sample_index
        for field in fields(baseline.thermo):
            np.testing.assert_equal(getattr(result.thermo, field.name), getattr(baseline.thermo, field.name))
        for field in fields(baseline.integ):
            old = getattr(baseline.integ, field.name)
            new = getattr(result.integ, field.name)
            if isinstance(old, pd.Series):
                pd.testing.assert_series_equal(old, new, check_exact=True)
            else:
                assert old is None and new is None
    assert not list(tmp_path.glob("pdos_*.ncmat"))
