"""Analyzer adapter for the shared NJOY Processing backend."""

from contextlib import contextmanager
from dataclasses import dataclass

from endf_parserpy import EndfParserPy

from analyzer.backends.njoy_engine import NjoyEngine
from analyzer.core_interfaces import BaseRunner
from core.data.input_pdos import PhononSpectra
from core.data.material_scattering import MaterialScatteringModel
from processing.backends.njoy_processor import NjoyProcessor
from processing.validators.endf_validator import make_endf_parser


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
        *,
        compiled_base_endf: bool = False,
        compiled_mf7_output: bool = False,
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
        compiled_base_endf : bool, optional
            Use the shared strict full-tape parser for the reference neutron
            evaluation during construction. Output tape parsing is independent.
        compiled_mf7_output : bool, optional
            Use strict full compiled decoding of tape24 for requests selecting
            both MF7/MT2 and MT4, then retain only the requested sections.
            Defaults to the legacy parser; MT2-only and MF3 remain Python.
        """
        self.temperature = float(temperature)
        self.mass_amu = float(mass_amu)
        self.processor = NjoyProcessor(
            njoy_exec=njoy_exec,
            temp_dir=temp_dir,
            base_endf_file=base_endf_file,
            base_leapr_file=base_leapr_file,
            **({"compiled_base_endf": True} if compiled_base_endf else {}),
        )

        self.base_endf_file = self.processor.base_endf_file
        self.base_leapr_file = self.processor.base_leapr_file
        self.njoy_exec = self.processor.njoy_exec
        self.temp_dir = str(self.processor.temp_dir)
        self.endf_parser = EndfParserPy()
        self._mf7_parser = None
        if compiled_mf7_output:
            parser = make_endf_parser()
            # Keep the existing selective Python path if the factory falls back.
            if not isinstance(parser, EndfParserPy):
                self._mf7_parser = parser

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

    def prepare_analysis_for_parser(self, runner_kwargs, parser_kwargs, parser):
        """Resolve opt-in native execution reductions for the built-in parser."""
        options = dict(self.prepare_analysis(runner_kwargs, parser_kwargs))
        # Never retain a previously prepared policy for another parser/request.
        options.pop("_njoy_prepare_only", None)
        options.pop("_njoy_leapr_only", None)
        options.pop("_preprocessing", None)
        if options.get("skip_native_thermodynamics") is True:
            from analyzer.parsers.njoy_parser import NjoyParser

            xs_flags = ("calc_xs_total", "calc_xs_inelastic", "calc_xs_elastic")
            thermo_only = (
                type(self) is NjoyRunner and type(parser) is NjoyParser
                and type(getattr(self, "processor", None)) is NjoyProcessor
                and parser_kwargs.get("calc_thermodynamics", True) is True
                and all(parser_kwargs.get(key, True) is False for key in xs_flags)
                and all(value is False for key, value in parser_kwargs.items()
                        if key.startswith("calc_") and key != "calc_thermodynamics")
            )
            if thermo_only:
                options["_njoy_prepare_only"] = True
        if options.get("leapr_only_analysis") is True:
            from analyzer.parsers.njoy_parser import NjoyParser

            # Only known MF7-derived observables may use a LEAPR-only job.
            # Cross-section defaults are True, so all three must be disabled.
            mf7_flags = (
                "calc_sab", "calc_dsf", "calc_scattering_kernel",
                "calc_angular_distribution", "calc_cosine_distribution",
                "calc_energy_distribution", "calc_ratios",
            )
            xs_flags = ("calc_xs_total", "calc_xs_inelastic", "calc_xs_elastic")
            known = {"calc_thermodynamics", *mf7_flags, *xs_flags}
            if (
                type(self) is NjoyRunner and type(parser) is NjoyParser
                and type(getattr(self, "processor", None)) is NjoyProcessor
                and all(parser_kwargs.get(key, True) is False for key in xs_flags)
                and any(parser_kwargs.get(key, False) is True for key in mf7_flags)
                and all(value is False or (key in known and value is True)
                        for key, value in parser_kwargs.items() if key.startswith("calc_"))
            ):
                options["_njoy_leapr_only"] = True
        return options

    @contextmanager
    def analysis_batch(self, runner_kwargs, parser, sample_count):
        """Opt in to Processing-owned neutron tapes for a full native batch."""
        from analyzer.parsers.njoy_parser import NjoyParser

        if (runner_kwargs.get("reuse_neutron_preprocessing") is True
                and sample_count > 1
                and type(self) is NjoyRunner
                and type(parser) is NjoyParser
                and type(self.processor) is NjoyProcessor
                and not runner_kwargs.get("_njoy_prepare_only")
                and not runner_kwargs.get("_njoy_leapr_only")):
            with self.processor.prepare_analysis_preprocessing(self.temperature) as prepared:
                yield {**runner_kwargs, "_preprocessing": prepared}
        else:
            yield runner_kwargs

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
        return self._execute_sample(
            spectrum, kwargs, prepare_only=kwargs.get("_njoy_prepare_only") is True,
            leapr_only=kwargs.get("_njoy_leapr_only") is True,
        )

    def _execute_sample(self, spectrum, kwargs, *, prepare_only=False, leapr_only=False):
        """Prepare the sample and optionally execute and decode the native tapes."""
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
            **({"_prepare_only": True} if prepare_only else {}),
            **({"_leapr_only": True} if leapr_only else {}),
            **({"_preprocessing": kwargs["_preprocessing"]}
               if "_preprocessing" in kwargs else {}),
        ) as execution:
            if prepare_only:
                if execution is not None:
                    raise RuntimeError("Unexpected native state in spectrum-only analysis.")
                return NjoyEngine(
                    base_endf_file=self.base_endf_file,
                    temperature=self.temperature,
                    mass_amu=self.mass_amu,
                    energy_grid=pdos.energy_grid,
                    pdos=pdos.density_values,
                    leapr_tree=None,
                    native_execution=False,
                )
            # Read both tapes while the Processing context still owns the temporary
            # files.
            sections = kwargs.get("_leapr_sections")
            leapr_tree = self._parse_leapr_tape(str(execution.tape_path("tape24")), sections)

            thermr_tree = None
            # An absent THERMR tape leaves the LEAPR scattering law available for
            # parsing.
            if leapr_only and execution.has_tape("tape26"):
                raise RuntimeError("Unexpected THERMR tape in LEAPR-only analysis.")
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
            leapr_only=leapr_only,
        )

    def _parse_leapr_tape(self, filename, sections):
        """Decode tape24 and retain the existing selective MF7 contract."""
        compiled = getattr(self, "_mf7_parser", None)
        if compiled is not None and sections == ((7, 2), (7, 4)):
            # Full strict decoding avoids the compiled selective control-record
            # incompatibility. Never retry a failed strict parse with Python.
            tree = compiled.parsefile(filename)
        else:
            selection = {} if sections is None else {"include": sections}
            tree = self.endf_parser.parsefile(filename, **selection)
        if sections is None:
            return tree
        thermal = tree.get(7, {})
        return {7: {mt: thermal[mt] for _, mt in sections if mt in thermal}}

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
