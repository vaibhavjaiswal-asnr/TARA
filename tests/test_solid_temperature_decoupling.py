"""Temperature selection through the fixed-reference solid entry points."""

from contextlib import contextmanager
from copy import deepcopy
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from analyzer.runners.njoy_runner import NjoyRunner
from application.ace_workflow import _process_njoy
from application.configuration import ApplicationConfigError, load_ace_config
from core.data.input_pdos import PhononSpectra
from input_output.leapr.core import LeaprFile
from input_output.leapr.temperature import resolve_solid_leapr_export, select_solid_leapr_reference
from input_output.leapr.workflows import (
    prepare_full_vibrational_template, serialize_leapr_spectrum, write_multiple_spectra,
)
from processing.backends.ncrystal_processor import NcrystalProcessor
from processing.backends.njoy_processor import NjoyProcessor
from processing.orchestrators.njoy_batch import NjoyBatchOrchestrator
from processing.validators.endf_validator import EndfValidator
from processing.validators.tsl_temperature import read_tsl_temperatures


FIXTURES = Path(__file__).parent / 'fixtures'


@pytest.fixture
def solid_with_modes():
    """Make a vibrational-only LEAPR fixture with two distinct sources and a reuse card."""
    source = LeaprFile.from_file(str(FIXTURES / 'tsl-HinH2O.leapr'))
    first, second = [deepcopy(next(b for b in source.temp_blocks if b['temp'] == t))
                     for t in (293.6, 295.)]
    for block in (first, second):
        block.update(tbeta=block['tbeta'] + block['twt'], twt=0., c=0.)
    second['oscillator_energies'] *= 1.01
    return source.get_writer_copy(
        temp_blocks=[first, second, {'temp': -900.}],
        run_control_params={**source.run_control_params, 'ntempr': 3},
    )


def test_source_selection_and_calculation_temperature(solid_with_modes):
    """Resolve reused cards, reject ambiguous sources, and validate kelvin values."""
    template = solid_with_modes
    with pytest.raises(ValueError, match='specify reference_temperature_k'):
        select_solid_leapr_reference(template)
    with pytest.raises(ValueError, match='not tabulated'):
        select_solid_leapr_reference(template, 123.)
    selected, temperature = resolve_solid_leapr_export(template, reference_temperature_k=900.)
    assert selected is template.temp_blocks[1]
    assert temperature == 295.
    for invalid in (0., -1., float('nan'), float('inf')):
        with pytest.raises(ValueError, match='finite and positive'):
            resolve_solid_leapr_export(template, invalid, reference_temperature_k=900.)

    template.temp_blocks[2]['temp'] = -293.6
    with pytest.raises(ValueError, match='distinct LEAPR sources'):
        select_solid_leapr_reference(template, 293.6)
    template.temp_blocks[1] = {**template.temp_blocks[0], 'temp': 295.}
    assert select_solid_leapr_reference(template)[0] is template.temp_blocks[0]
    template.temp_blocks[0]['twt'] = .1
    template.temp_blocks[2]['temp'] = -900.
    with pytest.raises(ValueError, match='zero translational contribution'):
        select_solid_leapr_reference(template, 293.6)


def test_solid_export_round_trip_preserves_modes(solid_with_modes, tmp_path):
    """Serialize real decks at unrelated temperatures with identical sampled parameters."""
    source = solid_with_modes
    prepared = prepare_full_vibrational_template(source, material_state='solid', reference_temperature_k=900.)
    sample = PhononSpectra(prepared.pdos)
    exported = []
    for temperature in (.01, 293.6123, 1500.):
        path = tmp_path / f'{temperature}.leapr'
        path.write_text(serialize_leapr_spectrum(
            source, sample, material_state='solid', reference_temperature_k=900., temperature=temperature,
        ))
        block = LeaprFile.from_file(str(path)).temp_blocks[0]
        assert block['temp'] == temperature
        exported.append(block)
    for key in ('nd', 'oscillator_energies', 'oscillator_weights', 'delta', 'tbeta', 'phonon_spectrum'):
        for block in exported[1:]:
            np.testing.assert_array_equal(block[key], exported[0][key])
    np.testing.assert_allclose(exported[0]['oscillator_energies'], source.temp_blocks[1]['oscillator_energies'])
    assert [block['temp'] for block in source.temp_blocks] == [293.6, 295., -900.]

    frame = pd.DataFrame([sample.density_values], columns=sample.energy_grid)
    write_multiple_spectra(source, frame, output_base='batch', directory=str(tmp_path),
                           temperature=1500., material_state='solid', reference_temperature_k=900.)
    reread = LeaprFile.from_file(str(tmp_path / 'batch1.leapr')).temp_blocks[0]
    assert reread['temp'] == 1500.
    np.testing.assert_array_equal(reread['oscillator_energies'], exported[0]['oscillator_energies'])


def test_solid_reference_options_conflict(solid_with_modes):
    """Keep the old liquid and legacy rules and reject conflicting source options."""
    source = solid_with_modes
    with pytest.raises(ValueError, match='Use reference_temperature_k'):
        prepare_full_vibrational_template(source, material_state='solid', temperature=295.)
    with pytest.raises(ValueError, match='only supported in explicit solid mode'):
        prepare_full_vibrational_template(source, material_state='liquid', reference_temperature_k=900.)
    for state in (None, 'liquid'):
        with pytest.raises(ValueError, match='tabulated'):
            serialize_leapr_spectrum(source, None, material_state=state, temperature=1500.)
    with pytest.raises(ValueError, match='preserve_temperature_parameters'):
        serialize_leapr_spectrum(source, None, material_state='solid', preserve_temperature_parameters=True)


def test_solid_discrete_mode_grid_covers_source_endpoint():
    """Keep the original continuum support when float rounding affects the refined grid."""
    graphite = LeaprFile.from_file(str(FIXTURES / 'input_2.leapr'))
    block = {**graphite.temp_blocks[0], 'nd': 1, 'tbeta': .8,
             'oscillator_energies': np.array([.075]), 'oscillator_weights': np.array([.2])}
    source = graphite.get_writer_copy(
        temp_blocks=[block], run_control_params={**graphite.run_control_params, 'ntempr': 1},
    )
    prepared = prepare_full_vibrational_template(source, material_state='solid')
    assert prepared.first_positive_energy_grid[-1] >= source.first_positive_energy_grid[-1]


def test_solid_continuous_export_interpolates_once(monkeypatch):
    """Use the first interpolation for normalization and writer output."""
    source = LeaprFile.from_file(str(FIXTURES / 'input_2.leapr'))
    sample = PhononSpectra(source.pdos)
    interpolate = np.interp
    grids = []

    def count_interpolation(grid, *args, **kwargs):
        grids.append(grid)
        return interpolate(grid, *args, **kwargs)

    monkeypatch.setattr(np, 'interp', count_interpolation)
    serialized = serialize_leapr_spectrum(
        source, sample, material_state='solid', output_spacing_ev=0.0001,
    )

    assert serialized
    assert len(grids) == 1


def test_ace_config_and_batch_use_selected_reference(monkeypatch, tmp_path):
    """Exercise configured sampling, batch preflight, and worker decks without running NJOY."""
    graphite = LeaprFile.from_file(str(FIXTURES / 'input_2.leapr'))
    first = graphite.temp_blocks[0]
    scale = np.linspace(1., 1.3, first['ni'])
    second = {**first, 'temp': 600., 'phonon_spectrum': first['phonon_spectrum'] * scale}
    source = graphite.get_writer_copy(temp_blocks=[first, second],
                                      run_control_params={**graphite.run_control_params, 'ntempr': 2})
    path = tmp_path / 'source.leapr'
    source.write(str(path))
    template = (FIXTURES.parents[1] / 'application/configs/ace_njoy_solid.toml').read_text()
    template = template.replace('../../tests/fixtures/input_2.leapr', 'source.leapr')
    config_path = tmp_path / 'ace.toml'
    decks = {}
    validated = []

    def capture_deck(self, leapr_deck, output_endf_path):
        """Parse the serialized LEAPR deck at the external-runner boundary."""
        output = Path(output_endf_path)
        output.write_text(leapr_deck)
        decks[output] = LeaprFile.from_file(str(output)).temp_blocks[0]

    def validate_temperature(file_path, requested_temperature, *, sample_id):
        """Check that the worker validates the requested output temperature."""
        block = decks[Path(file_path)]
        assert block['temp'] == requested_temperature
        validated.append(sample_id)

    monkeypatch.setattr(NjoyProcessor, 'execute_leapr', capture_deck)
    monkeypatch.setattr(EndfValidator, 'validate_sab_tape', lambda self, file_path: True)
    monkeypatch.setattr(EndfValidator, 'validate_tsl_temperature', staticmethod(validate_temperature))

    config_path.write_text(template.replace('temperature_k = 296.0', 'temperature_k = 250.0'))
    with pytest.raises(ValueError, match='outside the original range'):
        _process_njoy(load_ace_config(config_path), tmp_path / 'legacy', Path(sys.executable))
    config_path.write_text(template.replace('[material]', '[material]\nreference_temperature_k = 600.0'))
    with pytest.raises(ApplicationConfigError, match='requires fixed_solid_reference'):
        load_ace_config(config_path)

    expected_pdos = prepare_full_vibrational_template(
        source, material_state='solid', reference_temperature_k=600.,
    ).pdos
    results = []
    for temperature in (250., 750.125):
        config_path.write_text(template.replace(
            'temperature_k = 296.0',
            f'temperature_k = {temperature}\nfixed_solid_reference = true\nreference_temperature_k = 600.0',
        ))
        tapes, ensemble = _process_njoy(
            load_ace_config(config_path), tmp_path / str(temperature), Path(sys.executable),
        )
        np.testing.assert_allclose(ensemble.reference.pdos, PhononSpectra(expected_pdos).pdos, rtol=2e-6)
        results.append((tapes, ensemble))

    (cold_tapes, cold), (hot_tapes, hot) = results
    expected_ids = [f'sample_{i:03d}' for i in range(len(cold) + 1)]
    assert list(cold_tapes) == list(hot_tapes) == expected_ids
    assert validated == expected_ids * 2
    for sid in expected_ids:
        np.testing.assert_array_equal(decks[Path(cold_tapes[sid])]['phonon_spectrum'],
                                      decks[Path(hot_tapes[sid])]['phonon_spectrum'])
    for index in range(len(cold)):
        np.testing.assert_array_equal(cold[index].density_values, hot[index].density_values)


def test_analyzer_forwards_reference_to_leapr(monkeypatch, tmp_path, solid_with_modes):
    """The analyzer carries the requested fixed source into its real LEAPR serialization."""
    processor = object.__new__(NjoyProcessor)
    processor._leapr_template = solid_with_modes
    runner = object.__new__(NjoyRunner)
    runner.processor = processor
    runner.base_endf_file = str(FIXTURES / 'n_1-H-001g.jeff')
    runner.temperature = 1500.
    runner.mass_amu = 1.
    runner.endf_parser = SimpleNamespace(parsefile=lambda *args, **kwargs: {})
    seen = []

    @contextmanager
    def collect_deck(leapr_module_text, temperature, *args):
        """Capture the deck and provide the tape interface consumed by the runner."""
        path = tmp_path / 'analysis.leapr'
        path.write_text(leapr_module_text)
        seen.append((temperature, LeaprFile.from_file(str(path)).temp_blocks[0]))
        yield SimpleNamespace(tape_path=lambda name: path, has_tape=lambda name: False, stdout_text='')

    monkeypatch.setattr(processor, '_require_analysis_template', lambda: None)
    monkeypatch.setattr(processor, '_execute_analysis_deck', collect_deck)
    source = prepare_full_vibrational_template(solid_with_modes, material_state='solid', reference_temperature_k=900.)
    runner.execute(1, PhononSpectra(source.pdos), material_state='solid', reference_temperature_k=900.)
    [(temperature, block)] = seen
    assert block['temp'] == temperature == 1500.
    np.testing.assert_allclose(block['oscillator_energies'], solid_with_modes.temp_blocks[1]['oscillator_energies'])


@pytest.mark.integration
def test_native_njoy_fixed_reference_writes_requested_temperatures(tmp_path):
    """Read the physical MF7 temperatures from real low/high NJOY evaluations."""
    executable = os.environ.get('TARA_NJOY_EXEC') or shutil.which('njoy')
    if executable is None:
        pytest.skip('Set TARA_NJOY_EXEC or install NJOY on PATH.')
    path = FIXTURES / 'input_2.leapr'
    source = LeaprFile.from_file(str(path))
    class ReferenceOnly(tuple):
        """An empty ensemble retaining the unperturbed spectrum."""

        reference = PhononSpectra(source.pdos)

    orchestrator = NjoyBatchOrchestrator(executable, n_jobs=1)
    for temperature in (250., 350.125):
        tapes = orchestrator.generate_ensemble_sab_tapes(
            ReferenceOnly(), str(tmp_path / str(temperature)), str(path), temperature=temperature,
            fixed_solid_reference=True,
        )
        assert read_tsl_temperatures(tapes['sample_000']) == pytest.approx((temperature,), abs=1e-4)


@pytest.mark.integration
def test_native_ncrystal_preserves_temperature_and_lock(tmp_path):
    """Read real fractional MF7 temperatures and preserve a native NCMAT lock."""
    source = FIXTURES / 'C_sg194_pyrolytic_graphite.ncmat'
    processor = NcrystalProcessor()
    for temperature in (293.6123, 350.1234):
        path = tmp_path / f'{temperature}.endf'
        processor.generate_sab_tape(str(source), temperature, 'graphite', str(path))
        assert read_tsl_temperatures(str(path)) == pytest.approx((temperature,), abs=1e-4)

    locked = tmp_path / 'locked.ncmat'
    _, body = source.read_text().split('\n', 1)
    locked.write_text('NCMAT v7\n' + body + '\n@TEMPERATURE\n  293.6\n')
    with pytest.raises(RuntimeError, match='incompatible with temperature'):
        processor.generate_sab_tape(str(locked), 350., 'graphite', str(tmp_path / 'locked.endf'))
