"""Analyzer adapter for the shared NJOY Processing backend."""

from dataclasses import dataclass

from endf_parserpy import EndfParserPy

from analyzer.backends.njoy_engine import NjoyEngine
from analyzer.core_interfaces import BaseRunner
from core.data.input_pdos import PhononSpectra
from core.data.material_scattering import MaterialScatteringModel
from processing.backends.njoy_processor import NjoyProcessor


class NjoyRunner(BaseRunner):
    """Adapt Analyzer requests to the reusable NJOY Processing backend."""

    def __init__(
        self,
        njoy_exec: str,
        base_endf_file: str,
        base_leapr_file: str,
        temperature: float,
        mass_amu: float,
        temp_dir: str = None,
    ):
        """Initialize the thin NJOY Analyzer adapter.

        Parameters
        ----------
        njoy_exec : str
            Path to the NJOY executable.
        base_endf_file : str
            Path to the unmodified base ENDF evaluation.
        base_leapr_file : str
            Path to the validated LEAPR input template.
        temperature : float
            Material temperature in kelvin.
        mass_amu : float
            Target atomic mass in atomic mass units.
        temp_dir : str, optional
            Directory for temporary execution resources.
        """
        self.temperature = float(temperature)
        self.mass_amu = float(mass_amu)
        self.processor = NjoyProcessor(
            njoy_exec=njoy_exec,
            temp_dir=temp_dir,
            base_endf_file=base_endf_file,
            base_leapr_file=base_leapr_file,
        )

        self.base_endf_file = self.processor.base_endf_file
        self.base_leapr_file = self.processor.base_leapr_file
        self.njoy_exec = self.processor.njoy_exec
        self.temp_dir = str(self.processor.temp_dir)
        self.endf_parser = EndfParserPy()

    def prepare_analysis(self, runner_kwargs: dict, parser_kwargs: dict) -> dict:
        """Choose the ENDF sections required by the standard NJOY parser.

        Parameters
        ----------
        runner_kwargs : dict
            Runner options. Set selective_endf=True to enable focused decoding.
        parser_kwargs : dict
            Standard NJOY parser observable flags.

        Returns
        -------
        dict
            Runner options for each sample, including the selected sections.
        """
        if not runner_kwargs.get("selective_endf", False):
            return runner_kwargs
        from analyzer.parsers.base_tsl_parser import BaseTslParser

        sections = [(7, 2)]  # Elastic scattering interpretation uses LTHR.
        wants_kernel = parser_kwargs.get("calc_sab", False) or any(
            BaseTslParser._requested_outputs(parser_kwargs).values()
        )
        if wants_kernel:
            sections.append((7, 4))
        return {**runner_kwargs, "_leapr_sections": tuple(sections)}

    def execute(
        self,
        sample_index: int,
        spectrum: PhononSpectra | MaterialScatteringModel,
        **kwargs,
    ) -> NjoyEngine:
        """Dispatch one spectrum or material through NJOY Processing.

        Parameters
        ----------
        sample_index : int
            Identifier of the stochastic sample being evaluated.
        spectrum : PhononSpectra or MaterialScatteringModel
            Vibrational spectrum or sampled liquid material.
        **kwargs : Any
            THERMR options and the optional LEAPR `export_full_spectra` flag.
            Set `material_state="solid"` to use a fixed vibrational reference
            and pass `reference_temperature_k` if the LEAPR sources differ.

        Returns
        -------
        NjoyEngine
            Calculated result in the declared return type.
        """
        del sample_index  # Execution identity is owned by Processing.

        leapr_options = {
            key: kwargs[key] for key in ("material_state", "reference_temperature_k") if key in kwargs
        }
        if isinstance(spectrum, MaterialScatteringModel):
            if (leapr_options.get("material_state") not in (None, "liquid")
                    or leapr_options.get("reference_temperature_k") is not None):
                raise ValueError("A sampled liquid material cannot use fixed solid reference options.")
            leapr_options = {}
            runner = _NjoyTranslationRunner(self.processor)
            pdos = spectrum.dynamics.continuous
        else:
            runner = _NjoyVibrationRunner(self.processor)
            pdos = spectrum

        # Both paths expose the same tape contract while Processing owns the sandbox.
        with runner.execute(
            spectrum,
            temperature=self.temperature,
            thermr_emax=kwargs.get("thermr_emax", 5.0),
            thermr_tol=kwargs.get("thermr_tol", 0.05),
            thermr_nbin=kwargs.get("thermr_nbin", 16),
            export_full_spectra=kwargs.get("export_full_spectra", False),
            **leapr_options,
        ) as execution:
            # Read both tapes while the Processing context still owns the temporary
            # files.
            sections = kwargs.get("_leapr_sections")
            selection = {} if sections is None else {"include": sections}
            leapr_tree = self.endf_parser.parsefile(str(execution.tape_path("tape24")), **selection)
            if sections is not None:
                # The parser can return unselected sections as lists of raw ENDF lines.
                thermal = leapr_tree.get(7, {})
                leapr_tree = {7: {mt: thermal[mt] for _, mt in sections if mt in thermal}}

            thermr_tree = None
            # An absent THERMR tape leaves the LEAPR scattering law available for
            # parsing.
            if execution.has_tape("tape26"):
                thermr_tree = self.endf_parser.parsefile(
                    str(execution.tape_path("tape26")),
                    include=[3],
                )

            stdout_text = execution.stdout_text

        return NjoyEngine(
            base_endf_file=self.base_endf_file,
            temperature=self.temperature,
            mass_amu=self.mass_amu,
            energy_grid=pdos.energy_grid,
            pdos=pdos.density_values,
            leapr_tree=leapr_tree,
            thermr_tree=thermr_tree,
            njoy_output_text=stdout_text,
        )

    def cleanup(self, runner_output: NjoyEngine) -> None:
        """Release Analyzer-owned resources; Processing already cleaned its sandbox.

        Parameters
        ----------
        runner_output : NjoyEngine
            Backend state returned by the runner for a single evaluation.
        """
        del runner_output


@dataclass(frozen=True)
class _NjoyVibrationRunner:
    """Delegate a vibrational realization to Processing.

    Parameters
    ----------
    processor : NjoyProcessor
        Configured NJOY backend shared by the public runner.
    """

    processor: NjoyProcessor

    def execute(self, spectrum, **options):
        """Return the Processing context for a vibrational sample.

        Parameters
        ----------
        spectrum : PhononSpectra
            Spectrum to inject into the reference template.
        **options : dict
            Temperature in kelvin and LEAPR and THERMR options.

        Returns
        -------
        contextlib.AbstractContextManager
            Context exposing the resulting tapes.
        """
        return self.processor.execute_analysis(spectrum, **options)


@dataclass(frozen=True)
class _NjoyTranslationRunner:
    """Delegate translation-only or joint material realizations to Processing.

    Parameters
    ----------
    processor : NjoyProcessor
        Configured NJOY backend shared by the public runner.
    """

    processor: NjoyProcessor

    def execute(self, material, **options):
        """Return the Processing context for a complete material sample.

        Parameters
        ----------
        material : MaterialScatteringModel
            Liquid realization containing spectrum and translation parameters.
        **options : dict
            Temperature in kelvin and LEAPR and THERMR options.

        Returns
        -------
        contextlib.AbstractContextManager
            Context exposing the resulting tapes.
        """
        return self.processor.execute_material_analysis(material, **options)
