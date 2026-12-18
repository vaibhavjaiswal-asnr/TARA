import numpy as np
import pandas as pd
import pytest

from analyzer.ensemble_analyzer import EnsembleAnalyzer
from analyzer.physics.data_models import (
    DifferentialData,
    EnsemblePhysicsData,
    IntegralData,
    PhysicsData,
    ThermodynamicsData,
)
from core.data.input_pdos import PhononSpectra
from core.data.spectra_ensemble import EnsembleGeneration, SamplingBlock, SpectraEnsemble


class MockRunner:
    """Record single-spectrum backend executions and cleanup calls."""

    def __init__(self):
        """Initialize the instance and its required state.
        """
        self.executed_indices = []
        self.cleaned_indices = []

    def execute(self, sample_index, spectrum, **kwargs):
        """Execute for the current workflow.

        Parameters
        ----------
        sample_index : object
            Identifier of the stochastic sample being evaluated.
        spectrum : object
            Source phonon spectrum to evaluate or perturb.
        **kwargs : Any
            Additional options accepted by the current interface.

        Returns
        -------
        dict
            Results associated with their sample, energy, or field identifiers.
        """
        assert isinstance(spectrum, PhononSpectra)
        self.executed_indices.append(sample_index)
        return {"sample_index": sample_index, "runner_kwargs": kwargs}

    def cleanup(self, output):
        """Cleanup for the current workflow.

        Parameters
        ----------
        output : object
            Generated backend or serialization output.
        """
        self.cleaned_indices.append(output["sample_index"])


class MockParser:
    """Return deterministic sample-dependent physics for aggregation tests."""

    def parse(self, sample_index, runner_output, **kwargs):
        """Parse for the current workflow.

        Parameters
        ----------
        sample_index : object
            Identifier of the stochastic sample being evaluated.
        runner_output : object
            Backend state returned by the runner for a single evaluation.
        **kwargs : Any
            Additional options accepted by the current interface.
        """
        thermo = ThermodynamicsData(
            teff=300.0 + sample_index,
            msd=0.01,
            debye_waller=0.5,
            b_factor=0.5,
            cv=10.0 + (sample_index * 2.0),
            entropy=5.0,
            zero_point_energy=0.1,
            free_energy=0.05,
            internal_energy=0.15,
            log_moment=0.0,
        )

        kernel_grids = {
            -1: [0.01, 0.02],
            0: [0.01, 0.02],
            1: [0.01, 0.02, 0.03],
            2: [0.01, 0.02, 0.02, 0.03],
            3: [0.01, 0.03],
        }
        kernel_grid = kernel_grids[sample_index]
        kernel_values = np.linspace(0.2, 0.8, len(kernel_grid))

        cosine_columns = [0.0, 0.5, 1.0] if sample_index in {1, 2} else [0.0, 1.0]
        cosine = pd.DataFrame(
            [np.linspace(0.0, 1.0, len(cosine_columns))],
            index=pd.Index([0.0253], name="Ein"),
            columns=cosine_columns,
        )

        integ = IntegralData(
            xs_total=pd.Series([1.0 + sample_index, 2.0 + sample_index], index=[0.01, 0.1]),
            scattering_kernel={
                0.0253: pd.Series(kernel_values, index=kernel_grid),
            },
            cosine_distribution=cosine,
        )
        return PhysicsData(
            sample_index=sample_index,
            thermo=thermo,
            diff=DifferentialData(),
            integ=integ,
        )


def _ensemble(n_samples: int = 4) -> SpectraEnsemble:
    """Ensemble for the current workflow.

    Parameters
    ----------
    n_samples : int, optional
        Number of stochastic samples to generate or select.

    Returns
    -------
    SpectraEnsemble
        Calculated result in the declared return type.
    """
    grid = np.array([0.0, 0.01, 0.02, 0.03])
    reference = PhononSpectra(pd.Series([0.0, 10.0, 10.0, 0.0], index=grid))
    density = np.vstack([reference.density_values] * n_samples)
    block = SamplingBlock(
        start_index=0,
        end_index=n_samples,
        boundaries=np.array([[0.0, 0.03]]),
        spatial_multipliers=np.zeros((n_samples, 1)),
        amplitude_multipliers=None,
    )
    generation = EnsembleGeneration(
        amplitude_method="fast",
        spatial_method="diffeomorphic",
        max_energy_shift_mev=1.0,
        max_amplitude_shift_pct=5.0,
        n_samples=n_samples,
        grid_partition_method="manual",
        manual_energy_ranges=((0.0, 0.03),),
        domain_splitting_strategy="fixed",
        correlation_strategy="random_group",
        variable_coupling="coupled",
        shared_grid_structure=True,
        freeze_origin=True,
    )
    return SpectraEnsemble(
        energy_grid=grid,
        density_matrix=density,
        generation=generation,
        sample_lengths=np.full(n_samples, grid.size),
        sampling_blocks=[block],
        reference=reference,
    )


def test_ensemble_analyzer_requires_spectra_ensemble():
    """
    Test that obsolete list-based Analyzer construction is rejected explicitly.
    """
    # Confirm that invalid inputs trigger the documented failure path.
    with pytest.raises(TypeError, match="SpectraEnsemble"):
        EnsembleAnalyzer([], MockRunner(), MockParser())


def test_ensemble_analyzer_compute_preserves_stochastic_identity_and_reference():
    """
    Test stochastic aggregation with a reference evaluated outside sample tables.

    Verifies that EnsembleAnalyzer.compute:
    - Uses the original SpectraEnsemble sample indices for stochastic results.
    - Evaluates ``ensemble.reference`` separately with the internal reference identifier.
    - Keeps stochastic DataFrames aligned with ``ensemble.pdos`` and ``sample_info``.
    - Cleans every backend result after parsing.
    """
    ensemble = _ensemble()
    runner = MockRunner()
    analyzer = EnsembleAnalyzer(ensemble, runner, MockParser())

    analyzer.compute(parallel=False)

    assert [result.sample_index for result in analyzer.raw_results] == [0, 1, 2, 3]
    assert analyzer.reference_result is not None
    assert analyzer.reference_result.sample_index == -1
    assert analyzer.thermo_df.index.tolist() == ensemble.pdos.index.tolist()
    # Confirm that aggregated results retain the stochastic provenance contract.
    assert analyzer.thermo_df.index.tolist() == ensemble.sample_info.index.tolist()
    assert runner.executed_indices == [0, 1, 2, 3, -1]
    assert runner.cleaned_indices == [0, 1, 2, 3, -1]
    assert -1 not in analyzer.thermo_df.index


def test_ensemble_analyzer_aligns_variable_and_duplicate_kinematic_grids():
    """
    Test coordinate-aware aggregation of sample-dependent kinematic outputs.

    Verifies that:
    - Dict[Ein, Series] results use the longest existing cleaned grid.
    - Duplicate source coordinates are collapsed before interpolation.
    - DataFrame-shaped multi-Ein results follow their dedicated aggregation path.
    - The resulting coordinate columns are unique for HDF5 serialization.
    """
    analyzer = EnsembleAnalyzer(_ensemble(), MockRunner(), MockParser())
    analyzer.compute(parallel=False, compute_reference=False)

    kernel = analyzer.scattering_kernel_dict[0.0253]
    cosine = analyzer.cosine_distribution_dict[0.0253]

    assert kernel.shape == (4, 3)
    assert kernel.columns.is_unique
    # Check the expected numerical agreement within the declared tolerance.
    np.testing.assert_allclose(kernel.columns.to_numpy(), [0.01, 0.02, 0.03])
    assert cosine.shape == (4, 3)
    assert cosine.columns.is_unique


def _legacy_alignment(series_by_sample):
    """Use the general alignment path as the regression reference."""
    prepared = [(int(i), EnsembleAnalyzer._prepare_series_for_alignment(series))
                for i, series in series_by_sample]
    canonical = max((series for _, series in prepared), key=lambda series: series.size)
    return EnsembleAnalyzer._stack_interpolated_series(prepared, canonical.index.copy())


@pytest.mark.parametrize("grid", [
    [0.0, 0.1, 0.2], [0.2, 0.1, 0.0], [0.1, -0.0, 0.2], [0.1], [],
])
def test_common_grid_alignment_preserves_exact_values_and_axis(grid, monkeypatch):
    """Stack exact common nodes without preparation or interpolation."""
    values = np.arange(len(grid), dtype=np.float64)
    if values.size:
        values[0] = -0.0
    index = pd.Index(grid, dtype=np.float64, name="native_coordinate")
    series = [(7, pd.Series(values, index=index)),
              (2, pd.Series(-values, index=index.copy(deep=True)))]
    expected = _legacy_alignment(series)

    def unexpected(*args):
        pytest.fail("Exact float64 common-grid alignment should not prepare or interpolate")

    monkeypatch.setattr(EnsembleAnalyzer, "_prepare_series_for_alignment", staticmethod(unexpected))
    monkeypatch.setattr(EnsembleAnalyzer, "_interpolate_clean_series", staticmethod(unexpected))
    result = EnsembleAnalyzer._align_series_collection(series)
    pd.testing.assert_frame_equal(result, expected, check_exact=True)
    assert result.to_numpy().tobytes() == expected.to_numpy().tobytes()
    assert result.columns.to_numpy().tobytes() == expected.columns.to_numpy().tobytes()
    assert result.index.tolist() == [7, 2]
    assert result.index.name == "Sample_Index"
    assert result.columns.name is None
    if values.size:
        assert not np.shares_memory(result.to_numpy(), series[0][1].to_numpy())


@pytest.mark.parametrize("series", [
    [(5, pd.Series([1., 2., 4.], index=[0., 0.1, 0.2])),
     (1, pd.Series([5., 3.], index=[0.1, 0.2]))],
    [(5, pd.Series([1., 2., 4.], index=[0., 0.1, 0.1])),
     (1, pd.Series([5., 3., 1.], index=[0., 0.1, 0.1]))],
    [(5, pd.Series([1., 2., 4.], index=[0., 0.1, 0.2])),
     (1, pd.Series([5., 3., 1.], index=[0.2, 0.1, 0.]))],
    [(5, pd.Series([1., 2.], index=[0., 0.1])),
     (1, pd.Series([], dtype=float, index=pd.Index([], dtype=float)))],
    [(5, pd.Series([1, 2], index=["0.0", "0.1"])),
     (1, pd.Series([5., 3.], index=[0., 0.1]))],
    [(5, pd.Series([1., 2.], index=[0., 0.1], dtype=np.float32)),
     (1, pd.Series([5., 3.], index=[0., 0.1], dtype=np.float32))],
])
def test_noncommon_or_nonstandard_grids_preserve_general_alignment(series):
    """Keep duplicate means, numeric conversion, reordering and zero support."""
    assert EnsembleAnalyzer._try_stack_common_grid(series) is None
    expected = _legacy_alignment(series)
    actual = EnsembleAnalyzer._align_series_collection(series)
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    assert actual.to_numpy().tobytes() == expected.to_numpy().tobytes()


@pytest.mark.parametrize("series, message", [
    (pd.Series([1., np.nan], index=[0., 0.1]), "values must be finite"),
    (pd.Series([1., np.inf], index=[0., 0.1]), "values must be finite"),
    (pd.Series([1., 2.], index=[0., np.nan]), "coordinates must be finite"),
    (pd.Series([1., 2.], index=[0., np.inf]), "coordinates must be finite"),
    (pd.Series([1., 2.], index=["0.0", "invalid"]), "must be numeric"),
])
def test_alignment_still_rejects_invalid_coordinates_and_values(series, message):
    """The shortcut must never hide invalid data from any sample."""
    valid = pd.Series([1., 2.], index=[0., 0.1])
    for collection in [[(3, series)], [(3, valid), (6, series)]]:
        with pytest.raises(ValueError, match=message):
            EnsembleAnalyzer._align_series_collection(collection)


def test_compute_common_grid_aggregates_match_general_path(monkeypatch):
    """Exercise the complete Analyzer handoff for both multi-energy forms."""
    class CommonGridParser(MockParser):
        def parse(self, sample_index, runner_output, **kwargs):
            result = super().parse(sample_index, runner_output, **kwargs)
            grid = np.array([0.3, 0.2, 0.1])
            values = np.linspace(0.1, 0.3, grid.size) + sample_index
            native = pd.Series(values, index=grid)
            result.integ.scattering_kernel = {0.0253: native}
            result.integ.angular_distribution = {0.0253: native * 2.0}
            result.integ.cosine_distribution = pd.DataFrame([values], index=[0.0253], columns=grid)
            result.integ.energy_distribution = pd.DataFrame([values * 2.0], index=[0.0253], columns=grid)
            return result

    keys = ["scattering_kernel", "angular_distribution", "cosine_distribution", "energy_distribution"]
    common = EnsembleAnalyzer(_ensemble(), MockRunner(), CommonGridParser(), [3, 1, 0])
    common.compute(parallel=False, retain_raw=False)
    monkeypatch.setattr(EnsembleAnalyzer, "_try_stack_common_grid", staticmethod(lambda _: None))
    general = EnsembleAnalyzer(_ensemble(), MockRunner(), CommonGridParser(), [3, 1, 0])
    general.compute(parallel=False, retain_raw=False)
    for key in keys:
        actual = getattr(common.extract([key]), key)[0.0253]
        expected = getattr(general.extract([key]), key)[0.0253]
        pd.testing.assert_frame_equal(actual, expected, check_exact=True)
        assert actual.to_numpy().tobytes() == expected.to_numpy().tobytes()
    assert common.reference_result.sample_index == general.reference_result.sample_index == -1


def test_ensemble_analyzer_extract_returns_requested_aggregates_only():
    """
    Test extraction of stochastic aggregate state without mixing in the reference.
    """
    analyzer = EnsembleAnalyzer(_ensemble(), MockRunner(), MockParser())
    analyzer.compute(parallel=False)

    data = analyzer.extract(["xs_total", "scattering_kernel", "xs_inelastic"])

    assert isinstance(data, EnsemblePhysicsData)
    assert data.xs_total is not None
    assert data.xs_total.index.tolist() == [0, 1, 2, 3]
    assert data.scattering_kernel is not None
    assert data.xs_inelastic is None
    assert -1 not in data.xs_total.index


def test_aggregate_only_preserves_outputs_and_metadata():
    """Keep the original ordering, alignment, reference and sample metadata."""
    from dataclasses import replace

    class ParserWithDifferential(MockParser):
        """Attach per-sample metadata and an individual differential table."""

        def parse(self, sample_index, runner_output, **kwargs):
            """Extend the regression fixture without changing its integral outputs."""
            result = super().parse(sample_index, runner_output, **kwargs)
            return replace(
                result, diff=DifferentialData(sab=pd.DataFrame([[2.0]])),
                metadata={"identity": sample_index},
            )

    ensemble = _ensemble()
    full = EnsembleAnalyzer(ensemble, MockRunner(), ParserWithDifferential(), [3, 1, 0])
    compact = EnsembleAnalyzer(ensemble, MockRunner(), ParserWithDifferential(), [3, 1, 0])
    full.compute(parallel=False)
    compact.compute(n_jobs=1, max_in_flight=2, retain_raw=False)

    assert compact.raw_results == []
    assert full.raw_results[0].diff.sab is not None
    pd.testing.assert_frame_equal(compact.reference_result.diff.sab, full.reference_result.diff.sab)
    pd.testing.assert_frame_equal(compact.xs_total_df, full.xs_total_df)
    pd.testing.assert_frame_equal(compact.scattering_kernel_dict[0.0253],
                                  full.scattering_kernel_dict[0.0253])
    assert compact.extract(["thermo"]).metadata == full.extract(["thermo"]).metadata
    with pytest.raises(RuntimeError, match="requires compute"):
        compact.reduce([3])
    compact.compute(parallel=False)
    assert compact.reduce([3]).raw_results[0].sample_index == 3


def test_worker_discards_differential_before_returning():
    """Return a compact result without mutating the parser-owned object."""
    from analyzer.ensemble_analyzer import _isolated_worker

    spectrum = _ensemble().reference
    runner = MockRunner()
    parser = MockParser()
    result = parser.parse(0, None)
    result.diff.sab = pd.DataFrame([[2.0]])
    parser.parse = lambda *args: result
    compact = _isolated_worker(0, spectrum, runner, parser, {}, {}, False)
    assert compact.diff.sab is None
    assert compact.integ is result.integ
    assert result.diff.sab is not None
    assert runner.cleaned_indices == [0]
