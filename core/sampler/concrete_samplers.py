"""
Main orchestration engine for TARA stochastic sampling.
"""

from collections.abc import Callable
from functools import cached_property
from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd

from core.config import TaraConfig, VibrationSamplingConfig
from core.data.input_pdos import PhononSpectra
from core.data.material_ensemble import MaterialEnsemble
from core.data.material_scattering import MaterialScatteringModel
from core.data.spectra_batch import PerturbationBatch, SpectrumBatch
from core.data.spectra_ensemble import (
    EnsembleGeneration,
    SamplingBlock,
    SpectraEnsemble,
)
from core.sampler.correlation_engine import get_correlation_strategy
from core.sampler.diffusion_sampler import DiffusionSampler
from core.sampler.parameter_space import ParameterSpaceSampler
from core.sampler.domain_partitioner import DomainPartitioner
from core.sampler.topology_strategy import get_topology_strategy
from core.sampler.reconstruction import (
    _reconstruction_multipliers,
    _validate_reconstruction_domains,
)

# Import the mathematical operators
from core.math_engine.batch_normalization import normalize_batch_support
from core.math_engine.bspline_fit import (
    BsplineAmplitudePerturber,
    BsplineFitter,
    apply_amplitude_perturbation,
)
from core.math_engine.fast_amplitude import FastAmplitudePerturber
from core.math_engine.diffeomorphic import (
    apply_spatial_warp as apply_diffeomorphic_warp,
    apply_spatial_warp_batch as apply_diffeomorphic_warp_batch,
)
from core.math_engine.segment_translation import (
    apply_spatial_warp as apply_segment_translation,
    apply_spatial_warp_batch as apply_segment_translation_batch,
)


class VibrationSampler:
    """
    Execute the stochastic sampling pipeline for phonon spectra.

    This orchestrator binds the configuration gateway, validated data model,
    domain topology, correlation strategy, amplitude perturbation method, and
    spatial perturbation method used to generate the final ensemble.

    Parameters
    ----------
    config : VibrationSamplingConfig
        Validated vibrational configuration.
    spectra : PhononSpectra
        Baseline phonon density of states.
    amplitude_method : {"precise", "fast"}, default="fast"
        Amplitude perturbation method. ``"precise"`` uses the constrained
        B-spline implementation, while ``"fast"`` uses direct domain scaling.
    spatial_method : {"diffeomorphic", "crossfade"}, default="diffeomorphic"
        Spatial perturbation method. ``"diffeomorphic"`` uses continuous
        coordinate warping. ``"crossfade"`` uses the valley-aware segment-translation
        implementation.

    Attributes
    ----------
    config : VibrationSamplingConfig
        Validated user configuration constraints.
    base_spectra : PhononSpectra
        Standardized baseline phonon spectrum.
    partitioner : DomainPartitioner
        Engine managing the energy-grid partitioning.
    topology_strategy
        Strategy controlling boundary variation across generated samples.
    correlation_engine
        Generator for orthogonal or correlated random domain multipliers.
    amplitude_method : str
        Normalized amplitude perturbation method.
    spatial_method : str
        Normalized spatial perturbation method.
    _amplitude_operator : callable
        Bound amplitude perturbation implementation.
    _spatial_operator : callable
        Bound spatial perturbation implementation.
    """

    def __init__(
        self,
        config: VibrationSamplingConfig,
        spectra: PhononSpectra,
        amplitude_method: str = "fast",
        spatial_method: str = "diffeomorphic",
    ) -> None:
        """
        Initialize the vibrational sampler.

        Parameters
        ----------
        config : VibrationSamplingConfig
            Validated vibrational configuration.
        spectra : PhononSpectra
            Baseline phonon density of states.
        amplitude_method : {"precise", "fast"}, default="fast"
            Amplitude perturbation method.
        spatial_method : {"diffeomorphic", "crossfade"}, default="diffeomorphic"
            Spatial perturbation method.

        Raises
        ------
        ValueError
            If an unsupported amplitude or spatial method is requested.
        """
        self.config = config
        self.base_spectra = spectra

        if not isinstance(spectra, PhononSpectra):
            raise ValueError("Vibrational sampling requires a PhononSpectra reference.")
        self._validate_single_spectrum_layout(spectra.energy_grid, spectra.density_values)
        area = spectra.integral
        if not np.isfinite(area) or area <= 0.0:
            raise ValueError("Reference spectrum must have a finite positive area.")

        self._initialize_amplitude_engine(amplitude_method)
        self._initialize_spatial_engine(spatial_method)

    @cached_property
    def partitioner(self) -> DomainPartitioner:
        """Return the domain partitioner on first use by generation or preview.

        Returns
        -------
        DomainPartitioner
            Partitioner initialized from the reference spectrum.
        """
        return DomainPartitioner(self.base_spectra, self.config)

    @cached_property
    def topology_strategy(self):
        """Return the stochastic topology planner on first use.

        Returns
        -------
        TopologyStrategy
            Planner selected by the current sampling configuration.
        """
        return get_topology_strategy(self.config, self.partitioner)

    @cached_property
    def correlation_engine(self):
        """Return the configured correlation strategy on first use.

        Returns
        -------
        CorrelationStrategy
            Strategy that supplies correlated perturbation draws.
        """
        return get_correlation_strategy(self.config)

    @cached_property
    def parameter_space(self) -> ParameterSpaceSampler:
        """Return the configured parameter design engine on first use.

        Returns
        -------
        ParameterSpaceSampler
            The configured Monte Carlo or Latin hypercube design engine.
        """
        return ParameterSpaceSampler(
            sampling_method=self.config.sampling_method, seed=self.config.random_seed,
        )

    def _initialize_amplitude_engine(self, amplitude_method: str) -> None:
        """
        Initialize the selected amplitude perturbation operator.

        Parameters
        ----------
        amplitude_method : {"precise", "fast"}
            Amplitude perturbation method. ``"precise"`` preserves the
            constrained B-spline methodology, while ``"fast"`` applies direct
            domain scaling with local smooth transitions.

        Raises
        ------
        ValueError
            If ``amplitude_method`` is not supported.
        """
        method = str(amplitude_method).strip().lower()
        if method not in {"precise", "fast"}:
            raise ValueError(
                "amplitude_method must be either 'precise' or 'fast'. "
                f"Got {amplitude_method!r}."
            )

        self.amplitude_method = method
        self.base_fitter = None
        self.precise_amplitude_engine = None
        self.fast_amplitude_engine = None

        if method == "precise":
            # Fit the constrained baseline once, then cache the sparse spline
            # basis and topology transforms used by the batched hot path.
            base_series = pd.Series(
                self.base_spectra.density_values,
                index=self.base_spectra.energy_grid,
            )
            self.base_fitter = BsplineFitter(base_series)
            self.base_fitter.find_best_n_splines(verbose=False)
            self.precise_amplitude_engine = BsplineAmplitudePerturber(
                x_grid=self.base_spectra.energy_grid,
                base_fitter=self.base_fitter,
            )
            self._amplitude_operator = self._apply_precise_amplitude
            self._amplitude_batch_operator = (
                self.precise_amplitude_engine.apply_batch
            )
        else:
            # Fast setup stores the baseline arrays and topology weights once.
            self.fast_amplitude_engine = FastAmplitudePerturber(
                x_grid=self.base_spectra.energy_grid,
                y_density=self.base_spectra.density_values,
            )
            self._amplitude_operator = self._apply_fast_amplitude
            self._amplitude_batch_operator = (
                self.fast_amplitude_engine.apply_batch
            )

    def _apply_precise_amplitude(
        self,
        x_grid: np.ndarray,
        boundaries: List[Tuple[float, float]],
        shifts: np.ndarray,
    ) -> np.ndarray:
        """
        Apply the constrained B-spline amplitude perturbation.

        Parameters
        ----------
        x_grid : numpy.ndarray
            Energy grid of the spectrum.
        boundaries : list of tuple of float
            Energy-domain boundaries.
        shifts : numpy.ndarray
            Per-domain relative amplitude shifts.

        Returns
        -------
        numpy.ndarray
            Perturbed density values.
        """
        return apply_amplitude_perturbation(
            x_grid=x_grid,
            base_fitter=self.base_fitter,
            boundaries=boundaries,
            shifts=shifts,
        )

    def _apply_fast_amplitude(
        self,
        x_grid: np.ndarray,
        boundaries: List[Tuple[float, float]],
        shifts: np.ndarray,
    ) -> np.ndarray:
        """
        Apply the fast domain-wise amplitude perturbation.

        Parameters
        ----------
        x_grid : numpy.ndarray
            Energy grid of the spectrum. The fast engine already stores the
            baseline grid, so this argument is accepted for operator symmetry.
        boundaries : list of tuple of float
            Energy-domain boundaries.
        shifts : numpy.ndarray
            Per-domain relative amplitude shifts.

        Returns
        -------
        numpy.ndarray
            Perturbed density values.
        """
        del x_grid
        return self.fast_amplitude_engine.apply(
            boundaries=boundaries,
            shifts=shifts,
        )

    def _initialize_spatial_engine(self, spatial_method: str) -> None:
        """
        Initialize the selected spatial perturbation operator.

        Parameters
        ----------
        spatial_method : {"diffeomorphic", "crossfade"}
            Spatial perturbation method. ``"diffeomorphic"`` uses the
            topology-preserving coordinate warp, while ``"crossfade"`` uses
            valley-aware segment translation.

        Raises
        ------
        ValueError
            If ``spatial_method`` is not supported.
        """
        method = str(spatial_method).strip().lower()

        aliases = {
            "diffeomorphic": "diffeomorphic",
            "warp": "diffeomorphic",
            "crossfade": "crossfade",
            "cross_fade": "crossfade",
            "cross-fade": "crossfade",
            "segment": "crossfade",
            "segment_translation": "crossfade",
        }

        if method not in aliases:
            raise ValueError(
                "spatial_method must be either 'diffeomorphic' or 'crossfade'. "
                f"Got {spatial_method!r}."
            )

        self.spatial_method = aliases[method]

        if self.spatial_method == "diffeomorphic":
            # Scalar execution is retained for previews and regression checks.
            # Ensemble generation uses the matrix implementation directly.
            self._spatial_operator = apply_diffeomorphic_warp
            self._spatial_batch_operator = apply_diffeomorphic_warp_batch
        else:
            # Valley-aware PCHIP translation exposes the same batch contract.
            # Its trusted reconstruction remains internally sample dependent.
            self._spatial_operator = apply_segment_translation
            self._spatial_batch_operator = apply_segment_translation_batch

    def generate_preview(self) -> SpectraEnsemble:
        """
        Generate deterministic extrema as a compact, unnormalized ensemble.

        The preview explores both signs of each active perturbation, keeping
        the established two- or four-state ordering. Its reference spectrum
        is stored separately and not counted among the extrema.

        Returns
        -------
        SpectraEnsemble
            Deterministic preview spectra and explicit perturbation metadata.

        Raises
        ------
        ValueError
            If neither perturbation type is active.
        RuntimeError
            If preview spectra cannot share a canonical energy-grid prefix.
        """
        boundaries = np.asarray(self.partitioner.base_partitions, dtype=np.float64)
        spatial, amplitude = self._preview_multiplier_states(len(boundaries))
        batch = self._preview_spectrum_batch(boundaries, spatial, amplitude)

        block = SamplingBlock(
            start_index=0,
            end_index=len(spatial),
            boundaries=boundaries,
            spatial_multipliers=spatial,
            amplitude_multipliers=amplitude,
        )
        return self._assemble_ensemble(
            batch.energy_grid,
            batch.density,
            batch.sample_lengths,
            (block,),
            auto_normalize_samples=False,
        )

    def _preview_multiplier_states(
        self,
        n_domains: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Construct ordered, full-domain endpoint multipliers for the preview.

        Parameters
        ----------
        n_domains : int
            Number of physical energy domains in the fixed preview topology.

        Returns
        -------
        tuple of numpy.ndarray
            Spatial and amplitude multiplier matrices, each containing one
            row per deterministic extreme state.

        Raises
        ------
        ValueError
            If both maximum perturbation magnitudes are zero.
        """
        shift_active = self.config.max_energy_shift_mev > 0.0
        amp_active = self.config.max_amplitude_shift_pct > 0.0

        if shift_active and amp_active:
            signs = ((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0))
        elif amp_active:
            signs = ((1.0, 1.0), (1.0, -1.0))
        elif shift_active:
            signs = ((1.0, 1.0), (-1.0, 1.0))
        else:
            raise ValueError(
                "Cannot generate preview extrema when both maximum "
                "perturbation magnitudes are zero."
            )

        endpoints = np.asarray(signs, dtype=np.float64)
        spatial = np.repeat(endpoints[:, 0:1], n_domains, axis=1)
        amplitude = np.repeat(endpoints[:, 1:2], n_domains, axis=1)
        return spatial, amplitude

    def _preview_spectrum_batch(
        self,
        boundaries: np.ndarray,
        spatial: np.ndarray,
        amplitude: np.ndarray,
    ) -> SpectrumBatch:
        """
        Pack scalar preview extrema without modifying their original areas.

        Scalar spatial operators are used to preserve historical previews,
        including the extension lengths produced by the crossfade method.

        Parameters
        ----------
        boundaries : numpy.ndarray
            Shared preview energy domains in eV.
        spatial : numpy.ndarray
            Spatial multipliers, one row per preview spectrum.
        amplitude : numpy.ndarray
            Amplitude multipliers, one row per preview spectrum.

        Returns
        -------
        SpectrumBatch
            Right-padded preview densities and original physical lengths.

        Raises
        ------
        RuntimeError
            If a generated spectrum does not share the canonical grid prefix.
        """
        energy_grid = self.base_spectra.energy_grid.copy()
        density = np.zeros((len(spatial), self._build_ensemble_capacity_grid().size))
        sample_lengths = np.empty(len(spatial), dtype=np.int64)
        domains = [tuple(domain) for domain in boundaries]
        for i, (spatial_row, amplitude_row) in enumerate(zip(spatial, amplitude)):
            grid, values = self._perturb_single_sample_arrays(
                boundaries=domains, spatial_multipliers=spatial_row,
                amplitude_multipliers=amplitude_row, normalize=False,
            )
            common = min(energy_grid.size, grid.size)
            if not np.allclose(grid[:common], energy_grid[:common], rtol=1e-10, atol=1e-12):
                raise RuntimeError(f"Preview {i} does not share the canonical energy-grid prefix.")
            if grid.size > energy_grid.size:
                energy_grid = grid
            if grid.size > density.shape[1]:
                density = np.pad(density, ((0, 0), (0, grid.size - density.shape[1])))
            density[i, :grid.size] = values
            sample_lengths[i] = grid.size

        return SpectrumBatch(energy_grid, density[:, :energy_grid.size], sample_lengths)

    def _reconstruct(
        self, *, boundaries, spatial_multipliers, amplitude_multipliers,
        energy_shift_mev, amplitude_shift_pct, mode, batch_size, rank,
    ) -> SpectrumBatch:
        """Validate one topology and evaluate it through the generation operators.

        Parameters
        ----------
        boundaries : array_like
            Recorded energy bounds in eV.
        spatial_multipliers, amplitude_multipliers : array_like or None
            Dimensionless perturbation state.
        energy_shift_mev, amplitude_shift_pct : array_like or None
            Alternative physical shifts in meV and percent.
        mode : {"stochastic", "preview"}
            Select the normalized matrix or unnormalized scalar operators.
        batch_size : int
            Largest stochastic matrix chunk.
        rank : int
            Required rank of each supplied perturbation array.

        Returns
        -------
        SpectrumBatch
            Validated rows in caller order with their physical support lengths.
        """
        if not isinstance(mode, str) or mode not in ("stochastic", "preview"):
            raise ValueError("mode must be 'stochastic' or 'preview'.")
        if (
            isinstance(batch_size, (bool, np.bool_))
            or not isinstance(batch_size, (int, np.integer))
            or batch_size <= 0
        ):
            raise ValueError("batch_size must be a positive integer.")
        domains = np.asarray(boundaries)
        if np.iscomplexobj(domains):
            raise ValueError("Domain boundaries must contain real values.")
        domains = domains.astype(np.float64, copy=False)
        _validate_reconstruction_domains(domains, self.base_spectra.energy_grid, self.spatial_method)
        spatial, amplitude = _reconstruction_multipliers(
            self.config, len(domains), mode, rank, spatial_multipliers,
            amplitude_multipliers, energy_shift_mev, amplitude_shift_pct,
        )
        if mode == "preview":
            return self._preview_spectrum_batch(domains, spatial, amplitude)
        return self._reconstruct_stochastic(domains, spatial, amplitude, int(batch_size))

    def _reconstruct_stochastic(self, domains, spatial, amplitude, batch_size) -> SpectrumBatch:
        """Evaluate recorded stochastic rows in bounded matrix chunks.

        Parameters
        ----------
        domains : numpy.ndarray
            Shared energy bounds in eV.
        spatial, amplitude : numpy.ndarray or None
            Validated full-domain multiplier rows. None for amplitude denotes coupling.
        batch_size : int
            Maximum rows per numerical evaluation.

        Returns
        -------
        SpectrumBatch
            Unit-area density rows on the canonical capacity grid.
        """
        # A recorded multiplier can exceed one by the provenance tolerance.
        peak = max(1.0, float(np.max(spatial)))
        grid = self._build_ensemble_capacity_grid(peak)
        if len(spatial) <= batch_size:
            batch = PerturbationBatch(0, len(spatial), domains, spatial, amplitude)
            return self._perturb_batch_arrays(batch, grid, normalize=True)

        density = np.zeros((len(spatial), grid.size), dtype=np.float64)
        lengths = np.empty(len(spatial), dtype=np.int64)
        for start in range(0, len(spatial), batch_size):
            stop = min(start + batch_size, len(spatial))
            rows = slice(start, stop)
            amplitude_rows = None if amplitude is None else amplitude[rows]
            batch = PerturbationBatch(start, stop, domains, spatial[rows], amplitude_rows)
            result = self._perturb_batch_arrays(batch, grid, normalize=True)
            self._validate_batch_result(batch, result, grid)
            self._store_batch_result(batch.start_index, result, density, lengths)
        return SpectrumBatch(grid, density, lengths)

    def generate_ensemble(
        self,
        batch_size: int = 512,
    ) -> SpectraEnsemble:
        """
        Generate the stochastic ensemble through matrix-batched operators.

        The topology strategy still defines scientifically meaningful blocks,
        while ``batch_size`` controls only the transient numerical workload.
        Each chunk is processed as a matrix through amplitude perturbation,
        spatial perturbation, validation, and normalization before being written
        directly into the final ensemble storage.

        Parameters
        ----------
        batch_size : int, default=512
            Maximum number of spectra evaluated simultaneously. This parameter
            affects computational memory and throughput only; it does not alter
            the stochastic model or generated random sequence.

        Returns
        -------
        SpectraEnsemble
            Generated spectra together with compact block-level provenance.

        Raises
        ------
        ValueError
            If ``config.n_samples`` is zero or negative, or if ``batch_size`` is
            not a positive integer.
        RuntimeError
            If a batch operator returns invalid arrays or a grid incompatible
            with the canonical TARA extension rule.
        """
        self._validate_generation_request(batch_size)
        capacity_grid = self._build_ensemble_capacity_grid()
        density_matrix = np.zeros(
            (self.config.n_samples, capacity_grid.size),
            dtype=np.float64,
        )
        sample_lengths = np.empty(self.config.n_samples, dtype=np.int64)
        sampling_blocks: List[SamplingBlock] = []

        def collect(block: SamplingBlock, start_index: int, spectra: SpectrumBatch) -> None:
            """Copy one validated batch into the assembled ensemble.

            Parameters
            ----------
            block : SamplingBlock
                Shared stochastic state for this batch's topology.
            start_index : int
                Global index of the batch's first row.
            spectra : SpectrumBatch
                Canonical grid and evaluated densities.
            """
            if start_index == block.start_index:
                sampling_blocks.append(block)
            self._store_batch_result(start_index, spectra, density_matrix, sample_lengths)

        self._generate_batches(int(batch_size), capacity_grid, collect)
        return self._assemble_ensemble(
            capacity_grid, density_matrix, sample_lengths, sampling_blocks,
        )

    def stream_ensemble(
        self, batch_size: int = 512, *,
        on_batch: Callable[[SamplingBlock, int, SpectrumBatch], None],
    ) -> EnsembleGeneration:
        """Evaluate stochastic vibrational batches without retaining their densities.

        Parameters
        ----------
        batch_size : int, optional
            Maximum number of spectra evaluated per callback.
        on_batch : callable
            Synchronous consumer of the topology's SamplingBlock, the global
            start index, and the validated SpectrumBatch.

        Returns
        -------
        EnsembleGeneration
            Generation settings for this stream, returned after it completes.

        Raises
        ------
        TypeError
            If on_batch is not callable.
        ValueError
            If the sample count or batch size is invalid.
        """
        if not callable(on_batch):
            raise TypeError("on_batch must be callable.")
        if isinstance(batch_size, (bool, np.bool_)):
            raise ValueError("batch_size must be a positive integer.")
        self._validate_generation_request(batch_size)
        generation = self._generation_record(self.config.n_samples)
        capacity_grid = self._build_ensemble_capacity_grid()
        callback_grid = capacity_grid.copy()
        callback_grid.setflags(write=False)
        monte_carlo = generation.sampling_method == "monte_carlo"

        def emit(block: SamplingBlock, start_index: int, spectra: SpectrumBatch) -> None:
            """Deliver a batch without exposing the sampler's grid or RNG state.

            Parameters
            ----------
            block : SamplingBlock
                Shared stochastic state for this batch's topology.
            start_index : int
                Global index of the batch's first row.
            spectra : SpectrumBatch
                Canonical grid and evaluated densities.
            """
            batch = SpectrumBatch(callback_grid.view(), spectra.density, spectra.sample_lengths)
            if not monte_carlo:
                on_batch(block, start_index, batch)
                return

            # Legacy Monte Carlo draws use NumPy's global state across topology blocks.
            state = np.random.get_state()
            try:
                on_batch(block, start_index, batch)
            finally:
                np.random.set_state(state)

        self._generate_batches(int(batch_size), capacity_grid, emit)
        return generation

    def _validate_generation_request(self, batch_size: int) -> None:
        """Check the sample count and numerical chunk size before generation.

        Parameters
        ----------
        batch_size : int
            Maximum number of rows evaluated together.
        """
        if self.config.n_samples <= 0:
            raise ValueError(
                "Cannot generate a stochastic ensemble with n_samples=0. "
                "Set n_samples > 0 or use generate_preview() instead."
            )
        if not isinstance(batch_size, (int, np.integer)) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")

    def _generate_batches(
        self, batch_size: int, capacity_grid: np.ndarray,
        on_batch: Callable[[SamplingBlock, int, SpectrumBatch], None],
    ) -> None:
        """Visit topology blocks in order and deliver their evaluated batches.

        Parameters
        ----------
        batch_size : int
            Maximum number of rows evaluated together.
        capacity_grid : numpy.ndarray
            Shared output grid in eV.
        on_batch : callable
            Consumer of the block, global start index, and evaluated spectra.
        """
        next_index = 0
        n_samples = self.config.n_samples
        for subensemble_id, (start_idx, end_idx, boundaries) in enumerate(
            self.topology_strategy.generate_topology_plan()
        ):
            if start_idx != next_index or not start_idx < end_idx <= n_samples:
                raise ValueError("Topology blocks must cover the ensemble in order without gaps.")
            self._generate_topology_block(
                subensemble_id, start_idx, end_idx, boundaries, batch_size, capacity_grid, on_batch,
            )
            next_index = end_idx
        if next_index != n_samples:
            raise ValueError("Topology blocks must cover the full ensemble.")

    def _generate_topology_block(
        self, subensemble_id, start_idx, end_idx, boundaries, batch_size, capacity_grid, on_batch,
    ) -> None:
        """Draw the complete stochastic design, then evaluate one batch at a time.

        Parameters
        ----------
        subensemble_id : int
            Index identifying the topology's random streams.
        start_idx, end_idx : int
            Half-open row range in the full ensemble.
        boundaries : sequence of tuple of float
            Domain bounds in eV.
        batch_size : int
            Maximum number of rows evaluated together.
        capacity_grid : numpy.ndarray
            Shared output grid in eV.
        on_batch : callable
            Consumer of the block, global start index, and evaluated spectra.
        """
        boundaries_arr = np.asarray(boundaries, dtype=np.float64)
        spatial, amplitude = self._draw_block_multipliers(
            end_idx - start_idx, len(boundaries), subensemble_id,
        )
        block = SamplingBlock(
            start_index=start_idx,
            end_index=end_idx,
            boundaries=boundaries_arr,
            spatial_multipliers=self._compact_multiplier_state(spatial),
            amplitude_multipliers=(
                None if self.config.variable_coupling == "coupled"
                else self._compact_multiplier_state(amplitude)
            ),
        )

        # Reuse the saved multipliers, including one-column correlated blocks.
        shape = (end_idx - start_idx, len(boundaries))
        spatial = np.broadcast_to(block.spatial_multipliers, shape)
        amplitude = (
            None if block.amplitude_multipliers is None
            else np.broadcast_to(block.amplitude_multipliers, shape)
        )

        # Chunk only the numerical work after the complete block design is available.
        for start in range(start_idx, end_idx, batch_size):
            stop = min(start + batch_size, end_idx)
            rows = slice(start - start_idx, stop - start_idx)
            batch = PerturbationBatch(
                start_index=start, end_index=stop, boundaries=block.boundaries,
                spatial_multipliers=spatial[rows],
                amplitude_multipliers=None if amplitude is None else amplitude[rows],
            )
            result = self._perturb_batch_arrays(batch, capacity_grid, normalize=True)
            self._validate_batch_result(batch, result, capacity_grid)
            on_batch(block, start, result)
            del result

    def _draw_block_multipliers(self, n_sub_samples: int, n_domains: int, subensemble_id: int):
        """Draw the complete stochastic multiplier matrices for one topology.

        Parameters
        ----------
        n_sub_samples, n_domains : int
            Number of rows and domains in the block.
        subensemble_id : int
            Index identifying the random streams.

        Returns
        -------
        tuple of numpy.ndarray
            Spatial and amplitude multiplier matrices. Coupled designs reuse one matrix.
        """
        # Each topology block is its own LHS universe. Parameter groups
        # have independent, stable named streams; coupling deliberately
        # reuses one group's coordinates rather than allocating new ones.
        coupled = self.config.variable_coupling == "coupled"
        spatial_active = (self.config.max_energy_shift_mev > 0 or coupled
                          or self.config.sampling_method == "monte_carlo")
        if spatial_active:
            spatial_multipliers = self.parameter_space.generate_domains(
                n_sub_samples, n_domains,
                correlation_strategy=self.config.correlation_strategy,
                subensemble_id=subensemble_id, group="vdos_spatial",
            )
        else:
            spatial_multipliers = np.zeros((n_sub_samples, n_domains))

        if coupled:
            amplitude_multipliers = spatial_multipliers
        elif (self.config.max_amplitude_shift_pct > 0
              or self.config.sampling_method == "monte_carlo"):
            amplitude_multipliers = self.parameter_space.generate_domains(
                n_sub_samples, n_domains,
                correlation_strategy=self.config.correlation_strategy,
                subensemble_id=subensemble_id, group="vdos_amplitude",
            )
        else:
            amplitude_multipliers = np.zeros((n_sub_samples, n_domains))
        return spatial_multipliers, amplitude_multipliers

    @staticmethod
    def _validate_batch_result(batch, result, capacity_grid) -> None:
        """Check that the result matches the requested batch and grid.

        Parameters
        ----------
        batch : PerturbationBatch
            Input batch carrying the expected sample range.
        result : SpectrumBatch
            Evaluated spectra and physical support lengths.
        capacity_grid : numpy.ndarray
            Canonical energy coordinates in eV.

        Raises
        ------
        RuntimeError
            If the result has an unexpected row count or energy grid.
        """
        if len(result.sample_lengths) != batch.end_index - batch.start_index:
            raise RuntimeError("The number of evaluated spectra does not match the batch.")
        if result.energy_grid.shape != capacity_grid.shape or not np.allclose(
            result.energy_grid, capacity_grid, rtol=1e-10, atol=1e-12,
        ):
            raise RuntimeError(
                "Batch spatial operator changed the canonical TARA "
                "energy grid. Ensemble aggregation does not interpolate."
            )

    @staticmethod
    def _store_batch_result(start_index, result, density_matrix, sample_lengths) -> None:
        """Copy validated rows into preallocated ensemble arrays.

        Parameters
        ----------
        start_index : int
            Global row index of the first batch sample.
        result : SpectrumBatch
            Evaluated spectra and physical lengths to copy.
        density_matrix, sample_lengths : numpy.ndarray
            Destination density rows and support lengths.
        """
        rows = slice(start_index, start_index + len(result.sample_lengths))
        density_matrix[rows, :] = result.density
        sample_lengths[rows] = result.sample_lengths

    def _generation_record(self, n_samples: int) -> EnsembleGeneration:
        """
        Build a metadata snapshot for a generated collection of spectra.

        Parameters
        ----------
        n_samples : int
            Actual number of spectra in the collection.

        Returns
        -------
        EnsembleGeneration
            Reusable snapshot shared by stochastic and preview ensembles.
        """
        manual_ranges = (
            None
            if self.config.manual_energy_ranges is None
            else tuple(
                (float(start), float(end))
                for start, end in self.config.manual_energy_ranges
            )
        )
        return EnsembleGeneration(
            amplitude_method=self.amplitude_method,
            spatial_method=self.spatial_method,
            max_energy_shift_mev=float(self.config.max_energy_shift_mev),
            max_amplitude_shift_pct=float(self.config.max_amplitude_shift_pct),
            n_samples=int(n_samples),
            grid_partition_method=str(self.config.grid_partition_method),
            automatic_partition_prominence_pct=float(
                self.config.automatic_partition_prominence_pct
            ),
            manual_energy_ranges=manual_ranges,
            domain_splitting_strategy=str(self.config.domain_splitting_strategy),
            correlation_strategy=str(self.config.correlation_strategy),
            variable_coupling=str(self.config.variable_coupling),
            shared_grid_structure=bool(self.config.shared_grid_structure),
            freeze_origin=bool(self.config.freeze_origin),
            sampling_method=self.config.sampling_method,
        )

    def _assemble_ensemble(
        self,
        energy_grid: np.ndarray,
        density_matrix: np.ndarray,
        sample_lengths: np.ndarray,
        sampling_blocks: Sequence[SamplingBlock],
        *,
        auto_normalize_samples: bool = True,
    ) -> SpectraEnsemble:
        """
        Assemble compact ensemble storage and shared generation metadata.

        Parameters
        ----------
        energy_grid : numpy.ndarray
            Canonical grid large enough for every sample.
        density_matrix : numpy.ndarray
            Right-padded density rows.
        sample_lengths : numpy.ndarray
            Unpadded physical support length of each row.
        sampling_blocks : sequence of SamplingBlock
            Provenance covering the complete ensemble.
        auto_normalize_samples : bool, default=True
            Whether lazy ``PhononSpectra`` reconstruction normalizes rows.

        Returns
        -------
        SpectraEnsemble
            Trimmed ensemble with reference spectrum and provenance.
        """
        max_points = int(np.max(sample_lengths))
        return SpectraEnsemble(
            energy_grid=energy_grid[:max_points],
            density_matrix=density_matrix[:, :max_points],
            generation=self._generation_record(len(sample_lengths)),
            sample_lengths=sample_lengths,
            sampling_blocks=sampling_blocks,
            reference=self.base_spectra,
            auto_normalize_samples=auto_normalize_samples,
        )

    def _build_ensemble_capacity_grid(self, max_multiplier: float = 1.0) -> np.ndarray:
        """
        Build a conservative shared grid for direct ensemble allocation.

        TARA spatial operators preserve the existing grid and may only extend
        the high-energy side. New points use the mean base-grid spacing. The
        configured maximum spatial shift therefore provides an upper bound on
        the number of extra points required by any sample.

        Parameters
        ----------
        max_multiplier : float, optional
            Maximum positive multiplier, allowing for provenance roundoff.

        Returns
        -------
        numpy.ndarray
            Preallocation grid large enough for every configured sample.

        Raises
        ------
        ValueError
            If the baseline spectrum has fewer than two energy points or an
            invalid mean grid spacing.
        """
        base_grid = np.asarray(
            self.base_spectra.energy_grid,
            dtype=np.float64,
        )
        if base_grid.size < 2:
            raise ValueError(
                "TaraSampler requires at least two baseline energy points."
            )

        # Examine adjacent grid differences to enforce ordering or locate transitions.
        dx = float(np.mean(np.diff(base_grid)))
        if not np.isfinite(dx) or dx <= 0.0:
            raise ValueError(
                "The baseline spectrum must have a positive mean grid spacing."
            )

        max_extension_eV = (self.config.max_energy_shift_mev * max_multiplier) / 1000.0
        if max_extension_eV <= 0.0:
            return base_grid.copy()

        # Both spatial implementations append two numerical guard points after
        # the minimum extension required to contain a positively shifted edge.
        n_extra = int(np.ceil(max_extension_eV / dx)) + 2
        extra_grid = base_grid[-1] + np.arange(
            1,
            n_extra + 1,
            dtype=np.float64,
        ) * dx
        # Assemble the grid segments in the order required by the reconstruction.
        return np.concatenate((base_grid, extra_grid))

    def _compact_multiplier_state(self, multipliers: np.ndarray) -> np.ndarray:
        """
        Compress a block multiplier matrix without losing stochastic information.

        Random-group correlation contains one independent value per sample even
        though its public array shape spans every domain. Only that first column
        is persisted; independent correlation retains the full matrix.

        Parameters
        ----------
        multipliers : numpy.ndarray
            Multiplier matrix returned by the configured correlation engine.

        Returns
        -------
        numpy.ndarray
            Full independent state or a one-column random-group state.
        """
        multipliers = np.asarray(multipliers, dtype=np.float64)
        if self.config.correlation_strategy == "random_group":
            return multipliers[:, :1]
        return multipliers

    def _perturb_batch_arrays(
        self,
        batch: PerturbationBatch,
        capacity_grid: np.ndarray,
        normalize: bool,
    ) -> SpectrumBatch:
        """
        Apply amplitude and spatial perturbations to one matrix batch.

        Parameters
        ----------
        batch : PerturbationBatch
            Shared topology and stochastic state for a contiguous sample chunk.
        capacity_grid : numpy.ndarray
            Canonical ensemble grid large enough for every configured shift.
        normalize : bool
            If True, normalize every generated spectrum to unit area.

        Returns
        -------
        SpectrumBatch
            Validated generated matrix and per-row physical support lengths.
        """
        boundaries = [
            (float(start), float(end))
            for start, end in np.asarray(batch.boundaries, dtype=np.float64)
        ]

        amplitude_multipliers = (
            batch.spatial_multipliers
            if batch.amplitude_multipliers is None
            else batch.amplitude_multipliers
        )

        amp_shifts = np.asarray(
            amplitude_multipliers,
            dtype=np.float64,
        ) * (self.config.max_amplitude_shift_pct / 100.0)
        peak_shifts = np.asarray(
            batch.spatial_multipliers,
            dtype=np.float64,
        ) * self.config.max_energy_shift_mev

        # 1. Evaluate amplitude perturbations for every row simultaneously.
        y_amplitude = self._amplitude_batch_operator(
            boundaries=boundaries,
            shifts=amp_shifts,
        )

        # 2. Apply spatial deformation through the selected batch engine. The
        # output always uses the preallocated canonical capacity grid.
        x_shifted, y_final, sample_lengths = self._spatial_batch_operator(
            x_grid=self.base_spectra.energy_grid,
            y_density=y_amplitude,
            boundaries=boundaries,
            shifts=peak_shifts,
            freeze_origin=self.config.freeze_origin,
            output_grid=capacity_grid,
        )

        spectrum_batch = SpectrumBatch(
            energy_grid=np.asarray(x_shifted, dtype=np.float64),
            density=np.asarray(y_final, dtype=np.float64),
            sample_lengths=np.asarray(sample_lengths, dtype=np.int64),
        )
        return self._validate_generated_batch(
            batch=spectrum_batch,
            normalize=normalize,
        )

    @staticmethod
    def _validate_generated_batch(
        batch: SpectrumBatch,
        normalize: bool,
    ) -> SpectrumBatch:
        """
        Validate and optionally normalize a generated spectrum matrix.

        Parameters
        ----------
        batch : SpectrumBatch
            Generated matrix on one canonical energy grid.
        normalize : bool
            Whether each physical sample support should integrate to unity.

        Returns
        -------
        SpectrumBatch
            The same batch with density values normalized in-place when
            requested.

        Raises
        ------
        RuntimeError
            If the grid, support lengths, density values, or integrated areas
            are physically invalid.
        """
        x_grid = np.asarray(batch.energy_grid, dtype=np.float64)
        density = np.asarray(batch.density, dtype=np.float64)
        sample_lengths = np.asarray(batch.sample_lengths, dtype=np.int64)

        interval_widths = VibrationSampler._validate_batch_layout(x_grid, density, sample_lengths)
        normalize_batch_support(density, sample_lengths, interval_widths, normalize=normalize)

        return SpectrumBatch(
            energy_grid=x_grid,
            density=density,
            sample_lengths=sample_lengths,
        )

    @staticmethod
    def _validate_batch_layout(x_grid, density, sample_lengths) -> np.ndarray:
        """Validate the grid and physical support of a generated batch.

        Parameters
        ----------
        x_grid : numpy.ndarray
            Shared energy grid in eV.
        density : numpy.ndarray
            Density matrix on the shared energy grid.
        sample_lengths : numpy.ndarray
            Number of valid grid points per sample row.

        Returns
        -------
        numpy.ndarray
            Shared interval widths in eV for trapezoidal integration.

        Raises
        ------
        RuntimeError
            If the grid, row lengths, or density shape are invalid.
        """
        if x_grid.ndim != 1 or x_grid.size < 2:
            raise RuntimeError(
                "Generated batch energy grid must contain at least two points."
            )
        if not np.all(np.isfinite(x_grid)):
            raise RuntimeError("Generated batch energy grid contains NaN or infinite values.")
        interval_widths = np.diff(x_grid)
        if np.any(x_grid < 0.0) or np.any(interval_widths <= 0.0):
            raise RuntimeError(
                "Generated batch energy grid must be strictly increasing and "
                "non-negative."
            )
        if not np.isclose(x_grid[0], 0.0, rtol=0.0, atol=1e-14):
            raise RuntimeError(
                "Generated TARA spectra must retain the zero-energy origin."
            )
        if density.ndim != 2 or density.shape[1] != x_grid.size:
            raise RuntimeError(
                "Generated density matrix does not match the batch energy grid."
            )
        if sample_lengths.size != density.shape[0]:
            raise RuntimeError(
                "Generated sample_lengths does not match the density row count."
            )
        if np.any(sample_lengths < 2) or np.any(sample_lengths > x_grid.size):
            raise RuntimeError(
                "Generated sample support lengths lie outside the canonical grid."
            )
        return interval_widths

    def _perturb_single_sample_arrays(
        self,
        boundaries: List[Tuple[float, float]],
        spatial_multipliers: np.ndarray,
        amplitude_multipliers: np.ndarray,
        normalize: bool,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply both perturbation stages and return NumPy arrays directly.

        Parameters
        ----------
        boundaries : list of tuple of float
            Energy-domain boundaries used for the perturbations.
        spatial_multipliers : numpy.ndarray
            Per-domain spatial multipliers bounded in ``[-1.0, 1.0]``.
        amplitude_multipliers : numpy.ndarray
            Per-domain amplitude multipliers bounded in ``[-1.0, 1.0]``.
        normalize : bool
            If True, normalize the resulting density to unit area in-place.

        Returns
        -------
        x_shifted : numpy.ndarray
            Generated energy grid in eV.
        y_final : numpy.ndarray
            Validated density values evaluated on ``x_shifted``.
        """
        x_grid = self.base_spectra.energy_grid.copy()

        amp_shifts = amplitude_multipliers * (
            self.config.max_amplitude_shift_pct / 100.0
        )
        peak_shifts = (
            spatial_multipliers * self.config.max_energy_shift_mev
        )

        # 1. Apply amplitude variation using the selected numerical engine.
        y_amp_shifted = self._amplitude_operator(
            x_grid=x_grid,
            boundaries=boundaries,
            shifts=amp_shifts,
        )

        # 2. Apply spatial variation to the amplitude-modified spectrum.
        x_shifted, y_final = self._spatial_operator(
            x_grid=x_grid,
            y_density=y_amp_shifted,
            boundaries=boundaries,
            shifts=peak_shifts,
            freeze_origin=self.config.freeze_origin,
        )

        return self._validate_generated_arrays(
            x_shifted=x_shifted,
            y_final=y_final,
            normalize=normalize,
        )

    @staticmethod
    def _validate_generated_arrays(
        x_shifted: np.ndarray,
        y_final: np.ndarray,
        normalize: bool,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Validate and optionally normalize one generated spectrum in NumPy.

        This reproduces the structural checks needed by ensemble generation
        without constructing a pandas ``Series`` and ``PhononSpectra`` object
        for every stochastic sample.

        Parameters
        ----------
        x_shifted : numpy.ndarray
            Generated energy grid in eV.
        y_final : numpy.ndarray
            Generated density values.
        normalize : bool
            Whether to normalize the density to unit integrated area.

        Returns
        -------
        x_shifted : numpy.ndarray
            Validated one-dimensional energy grid.
        y_final : numpy.ndarray
            Validated and optionally normalized density values.

        Raises
        ------
        RuntimeError
            If arrays are malformed, non-finite, negative, non-monotonic, do
            not start at the TARA origin, or have non-positive integrated area.
        """
        x_shifted = np.asarray(x_shifted, dtype=np.float64)
        y_final = np.asarray(y_final, dtype=np.float64)

        VibrationSampler._validate_single_spectrum_layout(x_shifted, y_final)

        # Integrate against the physical coordinate grid, accounting for nonuniform spacing.
        area = float(np.trapezoid(y_final, x_shifted))
        if not np.isfinite(area) or area <= 0.0:
            raise RuntimeError(
                "Generated phonon density must have a positive finite integral."
            )

        if normalize:
            # The mathematical operators already return owned output arrays in
            # the normal path, so in-place scaling avoids another large allocation.
            y_final /= area

        return x_shifted, y_final

    @staticmethod
    def _validate_single_spectrum_layout(x_shifted, y_final) -> None:
        """Validate the physical coordinate and density arrays for one spectrum.

        Parameters
        ----------
        x_shifted, y_final : numpy.ndarray
            Generated energy grid in eV and its density values.

        Raises
        ------
        RuntimeError
            If the arrays, zero-energy origin, or density are invalid.
        """
        if x_shifted.ndim != 1 or y_final.ndim != 1:
            raise RuntimeError(
                "Generated spectrum arrays must be one-dimensional."
            )
        if x_shifted.size != y_final.size or x_shifted.size < 2:
            raise RuntimeError(
                "Generated energy and density arrays must have equal length "
                "and contain at least two points."
            )
        if not np.all(np.isfinite(x_shifted)) or not np.all(np.isfinite(y_final)):
            raise RuntimeError(
                "Generated spectrum contains NaN or infinite values."
            )
        if np.any(x_shifted < 0.0) or np.any(np.diff(x_shifted) <= 0.0):
            raise RuntimeError(
                "Generated energy grid must be strictly increasing and non-negative."
            )
        if not np.isclose(x_shifted[0], 0.0, rtol=0.0, atol=1e-14):
            raise RuntimeError(
                "Generated TARA spectra must retain the zero-energy origin."
            )
        if np.any(y_final < 0.0):
            raise RuntimeError(
                "Generated phonon density contains negative values."
            )

    def _perturb_single_sample(
        self,
        boundaries: List[Tuple[float, float]],
        spatial_multipliers: np.ndarray,
        amplitude_multipliers: np.ndarray,
        auto_normalize: bool = True,
    ) -> PhononSpectra:
        """
        Apply perturbations and return one user-facing ``PhononSpectra`` object.

        This wrapper is retained for deterministic previews and explicit
        single-spectrum use. Full ensemble generation uses the NumPy-first
        ``_perturb_single_sample_arrays`` path instead.

        Parameters
        ----------
        boundaries : list of tuple of float
            Energy-domain boundaries used for the perturbations.
        spatial_multipliers : numpy.ndarray
            Per-domain spatial multipliers bounded in ``[-1.0, 1.0]``.
        amplitude_multipliers : numpy.ndarray
            Per-domain amplitude multipliers bounded in ``[-1.0, 1.0]``.
        auto_normalize : bool, default=True
            Whether the returned ``PhononSpectra`` normalizes itself.

        Returns
        -------
        PhononSpectra
            Perturbed phonon spectrum.
        """
        x_shifted, y_final = self._perturb_single_sample_arrays(
            boundaries=boundaries,
            spatial_multipliers=spatial_multipliers,
            amplitude_multipliers=amplitude_multipliers,
            normalize=False,
        )

        new_series = pd.Series(y_final, index=x_shifted)
        return PhononSpectra(
            new_series,
            auto_normalize=auto_normalize,
        )


class TaraSampler:
    """Generate a vibrational, translational, or joint sampling ensemble.

    Parameters
    ----------
    config : TaraConfig
        Vibrational bounds and optional diffusion settings.
    spectra : PhononSpectra, optional
        Explicit vibrational reference. When omitted, use the continuous
        spectrum of ``material``.
    amplitude_method : {"precise", "fast"}, default="fast"
        Amplitude perturbation method for vibration sampling.
    spatial_method : {"diffeomorphic", "crossfade"}, default="diffeomorphic"
        Spatial perturbation method for vibration sampling.
    material : MaterialScatteringModel, optional
        Reference material. An Egelstaff--Schofield liquid is required when
        diffusion sampling is enabled.
    """

    def __init__(
        self,
        config: TaraConfig,
        spectra: PhononSpectra | None = None,
        amplitude_method: str = "fast",
        spatial_method: str = "diffeomorphic",
        *,
        material: MaterialScatteringModel | None = None,
    ) -> None:
        """Set up the active sampling components.

        Parameters
        ----------
        config : TaraConfig
            Shared vibration and diffusion settings.
        spectra : PhononSpectra or None, optional
            Explicit reference spectrum, if supplied.
        amplitude_method : {"precise", "fast"}, optional
            Vibration amplitude method. Default is "fast".
        spatial_method : {"diffeomorphic", "crossfade"}, optional
            Vibration spatial method. Default is "diffeomorphic".
        material : MaterialScatteringModel or None, optional
            Physical reference used for diffusion or to supply a spectrum.

        Raises
        ------
        ValueError
            If an active sampling component lacks its required reference.
        """
        self.config = config
        self._diffusion_sampler = (
            self._make_diffusion_sampler(config, material) if config.diffusion_enabled else None
        )
        self._vibration_sampler = (
            self._make_vibration_sampler(config, spectra, material, amplitude_method, spatial_method)
            if config.vibration_enabled else None
        )

    @staticmethod
    def _make_diffusion_sampler(config, material) -> DiffusionSampler:
        """Initialize diffusion with the experiment's appropriate random stream.

        Parameters
        ----------
        config : TaraConfig
            Configuration with active diffusion.
        material : MaterialScatteringModel or None
            Reference material for translation.

        Returns
        -------
        DiffusionSampler
            Configured sampler for translation parameters.

        Raises
        ------
        ValueError
            If the required liquid reference is absent.
        """
        if material is None:
            raise ValueError("Diffusion sampling requires a reference material.")
        seed = config.random_seed
        if config.sampling_method == "monte_carlo":
            # Retain the historical ACE stream independently of VDOS draws.
            seed = int(np.random.SeedSequence([seed, 0xD1FF]).generate_state(1)[0])
        return DiffusionSampler(
            material, config.diffusion, seed=seed, sampling_method=config.sampling_method,
        )

    @staticmethod
    def _make_vibration_sampler(config, spectra, material, amplitude_method, spatial_method) -> VibrationSampler:
        """Resolve a reference spectrum and initialize vibrational perturbations.

        Parameters
        ----------
        config : TaraConfig
            Configuration with active vibrational perturbations.
        spectra : PhononSpectra or None
            Explicit reference spectrum, if supplied.
        material : MaterialScatteringModel or None
            Material whose continuous spectrum can supply the reference.
        amplitude_method, spatial_method : str
            Selected vibration perturbation operators.

        Returns
        -------
        VibrationSampler
            Initialized vibrational sampler.

        Raises
        ------
        ValueError
            If neither source provides a vibrational spectrum.
        """
        if spectra is None:
            if material is None:
                raise ValueError("Vibration sampling requires a reference spectrum or material.")
            spectra = material.dynamics.continuous
        return VibrationSampler(config, spectra, amplitude_method, spatial_method)

    def __getattr__(self, name: str):
        """Resolve a legacy vibration diagnostic on the internal sampler.

        Parameters
        ----------
        name : str
            Attribute name requested from the public façade.

        Returns
        -------
        object
            Value provided by the vibrational sampler.

        Raises
        ------
        AttributeError
            If vibration is inactive or the attribute is absent.
        """
        vibration = object.__getattribute__(self, "_vibration_sampler")
        if vibration is None:
            raise AttributeError(name)
        return getattr(vibration, name)

    def reconstruct_sample(
        self, *, boundaries: np.ndarray,
        spatial_multipliers: np.ndarray | None = None,
        amplitude_multipliers: np.ndarray | None = None,
        energy_shift_mev: np.ndarray | None = None,
        amplitude_shift_pct: np.ndarray | None = None,
        mode: str = "stochastic",
    ) -> PhononSpectra:
        """Replay one vibrational spectrum on its physical support.

        Parameters
        ----------
        boundaries : array_like
            Recorded domains in eV with shape (n_domains, 2).
        spatial_multipliers, amplitude_multipliers : array_like or None, optional
            Dimensionless state in [-1, 1], one value per domain, or one
            value for random-group correlation. For coupled stochastic state,
            supply spatial_multipliers and leave amplitude_multipliers unset.
        energy_shift_mev, amplitude_shift_pct : array_like or None, optional
            Physical shifts in meV and percent, as an alternative to
            multipliers. A disabled physical shift may be omitted or zero.
        mode : {"stochastic", "preview"}, optional
            Replay normalized stochastic samples or unnormalized preview states.

        Returns
        -------
        PhononSpectra
            The reconstructed vibrational spectrum without right-side padding.

        Raises
        ------
        ValueError
            If vibrational sampling is inactive or the recorded inputs are invalid.
        RuntimeError
            If the operators produce an invalid spectrum.
        """
        energy_grid, density = self.reconstruct_sample_arrays(
            boundaries=boundaries, spatial_multipliers=spatial_multipliers,
            amplitude_multipliers=amplitude_multipliers, energy_shift_mev=energy_shift_mev,
            amplitude_shift_pct=amplitude_shift_pct, mode=mode,
        )
        return PhononSpectra.from_standardized(
            energy_grid, density, original_starts_at_zero=True, normalized=mode == "stochastic",
        )

    def reconstruct_sample_arrays(
        self, *, boundaries: np.ndarray,
        spatial_multipliers: np.ndarray | None = None,
        amplitude_multipliers: np.ndarray | None = None,
        energy_shift_mev: np.ndarray | None = None,
        amplitude_shift_pct: np.ndarray | None = None,
        mode: str = "stochastic",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Replay one vibrational spectrum as arrays on its physical support.

        Parameters
        ----------
        boundaries : array_like
            Recorded domains in eV with shape (n_domains, 2).
        spatial_multipliers, amplitude_multipliers : array_like or None, optional
            One-dimensional state in [-1, 1], with one value per domain
            or one shared value for random-group correlation. For coupled
            stochastic replay, supply spatial_multipliers and omit amplitude_multipliers.
        energy_shift_mev, amplitude_shift_pct : array_like or None, optional
            One-dimensional shifts in meV and percent, as an alternative to
            multipliers. A disabled physical shift may be omitted or zero.
        mode : {"stochastic", "preview"}, optional
            Replay normalized stochastic samples or unnormalized preview states.

        Returns
        -------
        energy_grid : numpy.ndarray
            One-dimensional float64 energy coordinates in eV, without padding.
        density : numpy.ndarray
            One-dimensional float64 phonon density in inverse eV on that grid.

        Notes
        -----
        The arrays are views of this call's result. Changing them does not
        affect the reference spectrum or other calls.

        Raises
        ------
        ValueError
            If vibrational sampling is inactive or the recorded inputs are invalid.
        RuntimeError
            If the operators produce an invalid spectrum.
        """
        if self._vibration_sampler is None:
            raise ValueError("Reconstruction requires active vibrational perturbations.")
        batch = self._vibration_sampler._reconstruct(
            boundaries=boundaries, spatial_multipliers=spatial_multipliers,
            amplitude_multipliers=amplitude_multipliers, energy_shift_mev=energy_shift_mev,
            amplitude_shift_pct=amplitude_shift_pct, mode=mode, batch_size=1, rank=1,
        )
        length = batch.sample_lengths[0]
        return batch.energy_grid[:length], batch.density[0, :length]

    def reconstruct_batch(
        self, *, boundaries: np.ndarray,
        spatial_multipliers: np.ndarray | None = None,
        amplitude_multipliers: np.ndarray | None = None,
        energy_shift_mev: np.ndarray | None = None,
        amplitude_shift_pct: np.ndarray | None = None,
        batch_size: int = 512,
        mode: str = "stochastic",
    ) -> SpectrumBatch:
        """Replay vibrational spectra sharing one recorded domain topology.

        Parameters
        ----------
        boundaries : array_like
            Recorded domains in eV with shape (n_domains, 2). Gaps are allowed.
        spatial_multipliers, amplitude_multipliers : array_like or None, optional
            Dimensionless state with shape (n_samples, n_domains), or
            (n_samples, 1) for random-group correlation. For coupled stochastic
            state, omit amplitude_multipliers and provide spatial_multipliers.
        energy_shift_mev, amplitude_shift_pct : array_like or None, optional
            Physical shifts in meV and percent, following the same row layout.
            Supply physical shifts or multipliers. A disabled physical shift
            may be omitted or zero.
        batch_size : int, optional
            Maximum number of rows evaluated together by stochastic operators.
            The output still holds every requested row.
        mode : {"stochastic", "preview"}, optional
            Use normalized matrix evaluation by default. Preview uses the
            original unnormalized scalar operators one row at a time.

        Returns
        -------
        SpectrumBatch
            Shared energy grid in eV, density rows in inverse eV, and
            physical lengths. Samples retain input order. Joint configurations
            return the vibrational component only.

        Raises
        ------
        ValueError
            If vibrational sampling is inactive or the recorded inputs are invalid.
        RuntimeError
            If the operators produce an invalid spectrum.
        """
        if self._vibration_sampler is None:
            raise ValueError("Reconstruction requires active vibrational perturbations.")
        return self._vibration_sampler._reconstruct(
            boundaries=boundaries, spatial_multipliers=spatial_multipliers,
            amplitude_multipliers=amplitude_multipliers, energy_shift_mev=energy_shift_mev,
            amplitude_shift_pct=amplitude_shift_pct, mode=mode, batch_size=batch_size, rank=2,
        )

    def generate_preview(self) -> SpectraEnsemble:
        """Return deterministic extrema for the configured vibration bounds.

        Returns
        -------
        SpectraEnsemble
            The vibrational reference and preview spectra.

        Raises
        ------
        ValueError
            If vibrational perturbations are inactive.
        """
        if self._vibration_sampler is None:
            raise ValueError("A preview requires active vibrational perturbations.")
        return self._vibration_sampler.generate_preview()

    def stream_ensemble(
        self, batch_size: int = 512, *,
        on_batch: Callable[[SamplingBlock, int, SpectrumBatch], None],
    ) -> EnsembleGeneration:
        """Generate a vibrational ensemble for a synchronous batch consumer.

        Parameters
        ----------
        batch_size : int, optional
            Maximum number of spectra evaluated per callback.
        on_batch : callable
            Consumer taking the shared topology block, the global start index,
            and a SpectrumBatch. Its energy grid is read-only. Slice each
            density row using its physical sample length. The callback must
            leave the sampler configuration and reference spectrum intact.

        Returns
        -------
        EnsembleGeneration
            Generation settings returned after successful delivery. The
            reference spectrum is not emitted as a stochastic sample.

        Notes
        -----
        A callback exception stops generation and propagates to the caller.
        Retaining batches in the callback increases memory usage. Under
        legacy Monte Carlo, any changes to NumPy's global random state made
        by the callback are restored before the sampler continues. Use a
        separate random generator for random work inside the callback.

        Raises
        ------
        ValueError
            If the configuration is not vibration-only, or the sample count
            or batch size is invalid.
        TypeError
            If on_batch is not callable.
        """
        if self._vibration_sampler is None or self._diffusion_sampler is not None:
            raise ValueError("Streaming generation requires vibration-only sampling.")
        return self._vibration_sampler.stream_ensemble(batch_size, on_batch=on_batch)

    def generate_ensemble(self, batch_size: int = 512) -> SpectraEnsemble | MaterialEnsemble:
        """Generate and return all stochastic samples for this experiment.

        Parameters
        ----------
        batch_size : int, default=512
            Maximum number of spectra evaluated together during vibration sampling.

        Returns
        -------
        SpectraEnsemble or MaterialEnsemble
            The reference and samples. With diffusion enabled, each material
            realization uses the matching vibrational sample when available.
        """
        spectra_ensemble = None
        if self._vibration_sampler is not None:
            spectra_ensemble = self._vibration_sampler.generate_ensemble(batch_size=batch_size)
        if self._diffusion_sampler is not None:
            return self._diffusion_sampler.generate_ensemble(
                self.config.n_samples, spectra_ensemble=spectra_ensemble,
            )
        return spectra_ensemble
