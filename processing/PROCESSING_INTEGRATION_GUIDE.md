# Processing Architecture: Processing Domain Integration Guide

## 1. Architectural Philosophy

The `processing` domain owns reusable external-backend execution infrastructure
and the persistent workflows built on top of it.

The optional `analyzer` domain may compose `processing.backends` and
`processing.deck_builders` for transient evaluations, but it must not depend on
Processing orchestrators or pipelines. Analyzer owns sample identity,
parallelism, aggregation, and physics extraction; Processing owns reusable
backend mechanics.

## 2. Shared Backend Boundary

`processing.backends` is the single source of truth for backend-specific
execution and transient resource management.

### NJOY

`NjoyProcessor` owns NJOY subprocess execution and sandbox lifecycle. NJOY deck
syntax belongs to `processing.deck_builders`.
The shared executable resolver checks for an executable file before launch.
`NjoyProcessor` uses the explicit setting first, then `TARA_NJOY_EXEC`, then
`njoy` on `PATH`. Use the underlying executable path for shell aliases.

### NCrystal

`NcrystalProcessor` owns:

* base NCMAT composer initialization and cloning;
* NCrystal-compatible VDOS preparation;
* temporary NCMAT creation;
* NCrystal material and `NuclearData` loading;
* transient NCMAT cleanup; and
* persistent `ncmat2endf` ENDF generation.

The solid processor supports both temporary Analyzer evaluation and
persistent MF7 generation. Both paths use `prepare_sample_material` for
sample-specific NCMAT creation. The solid template exporter delegates native
calculations directly to `generate_sab_tape`, while `create_analysis_state`
additionally loads the Analyzer's material and `NuclearData` objects. The
converter summary validates the requested element before the existing tape
selection and copy. The liquid capture backend has its own resource lifecycle.


## Solid NCrystal Analyzer native initialization

The built-in Analyzer can request `SolidAnalysisOptions` when creating a
transient state. The direct path uses the native Info/VDOS API for target mass
and effective temperature instead of preparing ENDF tables. Selective mode
also requests only the necessary native scattering and absorption handles.

The audited NCrystal 4.4.6 path is restricted to ordinary single-phase,
natural-element VDOS materials. Other versions, isolated species, unsupported
dynamics and special native configurations retain the legacy path. The default
Processing call still creates the full legacy state. No cache policy or
material-preparation behavior changes.

## NCrystal Analyzer two-grid contract (VDOS output vs internal analysis)

For transient solid-material analysis, `NcrystalProcessor.create_analysis_state`
is expected to provide two representations of the selected atom’s PDOS:

- `energy_grid` / `pdos`: full Core sampling arrays, including the dense Debye
  reconstruction down to zero, used by Analyzer thermodynamics.
- `backend_energy_grid` / `backend_pdos`: precisely the arrays injected into the
  generated NCMAT, following the selected atom's original source spacing and
  any valid high-energy extension. Used by NCrystal's `extractKnl`/`extractGn`.

Do not send the full internal `E=0` grid to NCrystal kernel extraction; that
API requires its first VDOS energy >=1e-5 eV. Processing is responsible for providing the arrays that the serializer
actually writes. The [transient-state regression](../tests/test_processing/test_ncrystal_processor.py)
checks both representations. It still detects a mismatch in the available
source snapshot. See the [test suite guide](../tests/README.md) for the
verification status.

## Liquid Analyzer extraction

`NCrystalLiquidAnalysisProcessor` owns transient material preparation and a
fresh child process for capturing the actual Liquids `SABData`. The separate
`liquid_capture` package contains the ABI-specific C++ adapter, one-time build
helper, child entry point and validated in-memory data contracts. Compile the
adapter once before scheduling a batch. The liquid Analysis processor does
this automatically when no capture library is supplied. Processing owns the
temporary build directory and uses an interprocess lock and source/library
identity cache. The build uses the installed NCrystal and plugin.

Analyzer runners call this backend directly; they must not call production
orchestrators or implement their own subprocess/temporary-file logic. The
backend returns arrays and provenance only, never C++ pointers or files whose
lifetime extends beyond the sandbox. Repeated and parallel calls receive
independent child environments and directories. The native component sum is
checked against the original material before returning results.

The capture route uses the Linux/ELF NCrystal 4.4.6 legacy constructor ABI.
The [Analyzer guide](../analyzer/BACKEND_INTEGRATION_GUIDE.md) describes the
normalization and observable scope.

## Native liquid cross sections and final states

`NcrystalProcessor.native_cross_sections` sends an aligned, contiguous
float64 energy array to the verified NCrystal 4.4.6 Scatter array API.
`native_final_states` uses `sampleScatterIsotropic(E, repeat=n_events)` at
one incident energy on the existing Scatter object. Both retain input and
output order, units and physical validation. Other native versions and
scalar-only adapters keep the original scalar loops. Native failures are
not retried, especially after potential RNG consumption. No seed, cache,
material initialization, output format or liquid physics policy changes.

For eligible single-species VDOS ensembles in multicomponent solids on
NCrystal 4.4.6, the built-in Analyzer can execute bounded process-local
blocks of up to four integral evaluations. Processing clears native caches
at entry and exit (including exceptions) instead of discarding unchanged
secondary-species data between samples. The actual written material is
rechecked before reuse. Standalone calls, export, liquids, isolated species,
legacy/direct modes, differential requests, explicit submission windows,
thread-based/custom Joblib backends and small worker allocations retain the
existing per-sample policy. Reference evaluation remains independent.
No native objects or cache blocks are returned across worker boundaries.

## Batch MF7 export

`NjoyBatchOrchestrator.generate_ensemble_sab_tapes` writes the reference and
stochastic LEAPR runs through the [LEAPR serializers](../input_output/IO_INTEGRATION_GUIDE.md).
For mode-bearing inputs, `export_full_spectra=False` selects native discrete
oscillator export. Use `True` when sampled peak shapes must be encoded in
the continuous table. Pass the original LEAPR file to the batch.

`NcrystalBatchOrchestrator.generate_ensemble_sab_tapes` sends solid NCMATs to
the solid converter and dispatches `@CUSTOM_LIQUIDS` materials to TARA's
experimental captured-kernel MF7 exporter. Select the target with `atom_label`.
The batch builds a temporary capture adapter when an existing
`liquid_options["capture_library"]` is absent. It infers the target atom
count `natom` from the NCMAT fractions for a small formula unit. For water
with hydrogen selected the inferred value is two.

Liquid export defaults to `vdoslux=0`, `epsilon_e_over_kt=20.0`, and
`emax_eV=0.1`. Treat these as research settings. Select a supported energy
limit and use the same value for the downstream NJOY configuration. The
liquid writer uses compact `LASYM=0` by default. Its lower-level writer
can retain the signed table with `LASYM=1`. The compact representation
needs its own physical checks against the captured kernel. Existing files
require an explicit `liquid_options={"force": True}` to replace them.

## Full ENDF validation

Use `processing.validators.endf_validator.make_endf_parser()` when a caller
needs the complete parsed ENDF mapping for its own downstream checks. The
factory uses `EndfParserCpp(validate_control_records=True)` when supported,
and otherwise selects `EndfParserPy` at construction. A parsing rejection is
not retried through the fallback. `EndfValidator.validate_sab_tape()` reuses
one parser per validator instance and still requires MF7/MT4 in a fully
parsed tape; temperature validation remains a separate check. The ACE
configuration factory uses the same parser selection. Validation checks file
structure and required sections, not the physical accuracy of a scattering law.

## ACE handoff

`AceGenerationConfig.from_endf` derives shared ACE settings from the base
neutron evaluation and the sample MF7 files. `UniversalAcePipeline.run`
then consumes the sample-to-path mapping for execution. Select
`save_njoy_input=True` to write the shared deck to `output_dir/njoy_ace.inp`.
To replay it, use a separate working directory with the base evaluation staged
as `tape20` and one sample MF7 as `tape70`.

Processing tests are grouped by contract. See
[NJOY liquid batch tests](../tests/test_processing/test_njoy_liquid_batch.py),
[NCrystal export tests](../tests/test_processing/test_ncrystal_solid_export.py),
and [ACE pipeline tests](../tests/test_processing/test_ace_pipeline.py).
File validation and successful processing establish the software handoff.
Comparisons with native kernels and transport checks establish the physical
scope of an evaluation.

### Bound backend concurrency

Set `n_jobs` to cap active Python workers. Each worker may also launch a native
NJOY or NCrystal subprocess. To bound queued sample inputs, supply
`max_in_flight` to either batch orchestrator or the ACE pipeline. Application
TOML accepts the same setting as `[execution].max_in_flight`. The limit caps
the size of each group submitted to the shared executor. Pick the worker count
using peak memory for the worker and its children. The window does not impose
a byte limit, and smaller groups can lose throughput when runtimes vary.
Results remain in input order.

NJOY LEAPR workers reuse one parsed template while its file identity and
timestamps match. The existing serializers create isolated sample-specific
writer copies. Parsed template reuse applies to LEAPR deck preparation.

### Opt-in NJOY neutron preprocessing reuse

For a multi-sample ACE batch, pass `reuse_neutron_preprocessing=True` to
`UniversalAcePipeline.run` or `run_from_directory` (or directly to
`NjoyBatchOrchestrator.process_ace_ensemble`). The parent executes neutron
MODER, RECONR and BROADR once and retains the native binary ENDF and PENDF.
Each worker stages private copies along with its own thermal input and executes
thermal MODER, THERMR and ACER. The saved `njoy_ace.inp` remains the complete,
standalone deck, not the dependent tail. The default and one-sample batch
retain the original path.

Analyzer uses the same Processing lifetime mechanism for its binary PENDF.
No persistent cache or binary rewriting is involved. The batch owns the
temporary files until all workers and the reference finish; a new batch
always rebuilds them. The base path, file identity, executable identity and
exact neutron prefix are checked before reuse. Inputs and executable must
remain unchanged for the duration of a batch. A shared preprocessing failure
raises before dispatch; per-sample ACE failures retain the existing handling.
Use the opt-in only after validating the exact NJOY runtime and inputs;
the native binary comparison evidence applies to NJOY 2016.79.
