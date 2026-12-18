# Thermal Scattering Modular Architecture: Backend Integration Guide

## 1. Architectural Philosophy

The `analyzer` domain is an optional downstream analysis layer. It composes Core data models with reusable backend-execution capabilities from Processing, while owning only analysis-specific adaptation, in-memory state, extraction, mathematics, and ensemble aggregation.

This framework strictly decouples **Execution** (owned by reusable Processing backends), **State** (Analyzer engines), **Extraction** (Analyzer parsers), and **Mathematics** (Analyzer physics utilities).

If you are adding a new nuclear data backend (e.g., FLASSH, FRENDY, ACE-generators), you **do not need to write any physical mathematics**. Multi-incident-energy integrations, Dynamic Structure Factors, and Thermodynamic integrations are mathematically universal and already implemented.

Your sole responsibility is to build the "Bridge" connecting your specific backend to our universal schema. This requires exactly three files:

1. **The Engine** (`analyzer/backends/<name>_engine.py`)
2. **The Runner** (`analyzer/runners/<name>_runner.py`)
3. **The Parser** (`analyzer/parsers/<name>_parser.py`)

---

## 2. Step 1: The Engine (State Container)

**Goal:** Prevent redundant disk I/O and maintain memory states between execution and parsing.
**Location:** `analyzer/backends/<name>_engine.py`

The Engine is a simple Python `@dataclass`. It receives the raw output from the Runner, loads any necessary files into RAM (as Python dictionaries, trees, or C++ pointers), and holds them so the Parser can read them instantly without touching the hard drive.

**Required Structure:**

* Must be a `@dataclass`.
* Must contain standard metadata: `temperature: float`, `mass_amu: float`, `energy_grid: np.ndarray`, `pdos: np.ndarray`.
* Must contain backend-specific parsed objects (e.g., `parsed_output_tree: Any`, `memory_pointer: Any`).

---

## 3. Step 2: The Runner (Execution Adapter)

**Goal:** Adapt an Analyzer request to reusable Processing execution primitives and return a loaded Engine.
**Location:** `analyzer/runners/<name>_runner.py`

The Runner is a thin adapter. It may select Processing deck builders, provide Analyzer-specific execution parameters, and load transient backend outputs into an Engine. It must not duplicate subprocess execution, sandbox management, or backend deck syntax already owned by `processing.backends` and `processing.deck_builders`.

**Required Structure:**

* Must inherit from `analyzer.core_interfaces.BaseRunner`.
* May depend on `processing.backends` and `processing.deck_builders`.
* Must not depend on `processing.orchestrators` or `processing.pipelines`; Analyzer retains ownership of ensemble iteration, parallelism, sample identity, and aggregation.
* **`execute(self, sample_index: int, spectrum, **kwargs)`**:
1. Translate Analyzer parameters into calls to reusable Processing deck/execution primitives.
2. Keep backend files transient unless the backend contract requires otherwise.
3. Load generated backend outputs into RAM while the Processing sandbox is alive.
4. Return the instantiated `<Name>Engine` containing those RAM-loaded objects.


* **`cleanup(self, runner_output: <Name>Engine)`**:
1. Release only Analyzer-owned resources. Processing-owned sandbox cleanup remains the responsibility of the Processing backend.



---

### Vibrational and material inputs

Pass a `SpectraEnsemble` to Analyzer for vibrational sampling, or a
`MaterialEnsemble` for translation-only or joint liquid sampling. The sample
and independent reference use the same public `NjoyRunner` or `NCrystalRunner`.
Each public runner delegates by input type to a private vibration or translation
runner. Both paths return the same engine type to the existing backend parser.

The liquid material path uses the composition and model layout of the selected
backend template. NJOY serializes the complete realization into the LEAPR input.
NCrystal updates the selected species' translation settings and writes the
sampled VDOS when it differs from the source. Processing owns both operations.

NCrystal evaluates whole-material cross sections natively. When an Analyzer
request needs a liquid kernel for differential quantities, or an active-species
selection needs component scattering, the public runner prepares the existing
capture adapter before workers start. Set `calc_thermodynamics=False` in parser
options when a study needs cross sections without thermodynamic observables.

### Batch thermodynamics for vibrational spectra

`calculate_thermodynamic_batch` in `analyzer.physics.thermodynamics` accepts
a shared energy grid in eV, a VDOS matrix in inverse eV, and the physical
point count for each row. Each row is integrated over its own physical
support using the actual energy coordinates. Positive-origin grids use
the Analyzer's quadratic Debye continuation. The density scale and scalar
kernel conventions are preserved, including the zero-temperature limits.

```python
from analyzer.physics.thermodynamics import calculate_thermodynamic_batch

values = calculate_thermodynamic_batch(
    batch.energy_grid, batch.density, batch.sample_lengths, temperature_k=293.6,
)
```

The default columns, in order, are `zero_point_energy`, `moment_-2`,
`moment_-1`, `moment_1`, `moment_2`, `log_moment`, `cv`, `entropy`,
`internal_energy`, and `msd`. Pass `properties` to choose column names
and order. `free_energy` and effective temperature (`teff`) are also
available. `mass_amu` defaults to 1 and scales MSD.

When consuming repeated `SpectrumBatch` callbacks on the same grid, create
one `ThermodynamicBatchCalculator(energy_grid, temperature_k, mass_amu,
properties)` for that grid and call `calculator.evaluate(batch.density,
batch.sample_lengths)` for each callback. Output rows follow input sample
order. Use the callback's start index to place them in the ensemble.
Coordinate the Numba thread limit with any outer process pool so that both
layers fit within the available CPUs.

## 4. Step 3: The Parser (Extraction Adapter)

**Goal:** Extract data from the Engine and funnel it into the universal mathematical schemas.
**Location:** `analyzer/parsers/<name>_parser.py`

The Parser receives the `Engine` and performs **zero file I/O**. It simply navigates the RAM-loaded objects and maps them to the `PhysicsData` schema.

**Required Structure:**

* Must inherit from `analyzer.parsers.base_tsl_parser.BaseTslParser`.
* Must implement `parse(self, sample_index: int, engine: <Name>Engine, **kwargs) -> PhysicsData`.
* The `parse` method must orchestrate three private methods:
1. **`_extract_thermodynamics(self, engine)`**: Extracts or calculates scalar properties. *Mandatory Rule:* Use the pre-built Numba kernels in `analyzer.physics.thermodynamics` (e.g., `calc_cv_numba(pdos, E, temp)`) to ensure backend-agnostic consistency. Returns a `ThermodynamicsData` object.
2. **`_extract_cross_sections(self, engine, integ, **kwargs)`**: Navigates the engine's memory to extract 1D integrated cross-sections (Total, Inelastic, Elastic). Interpolates them onto the target `energy_grid` and populates the `integ: IntegralData` object.
3. **`_extract_kinematics(self, engine, diff, integ, **kwargs)`**:
* Navigates the engine's memory to extract the $\alpha$ grid, $\beta$ grid, and the Thermal Scattering Law matrix values.
* Formats these strictly into a Pandas DataFrame: `sab_df = pd.DataFrame(sab_matrix, index=alpha_grid, columns=beta_grid)`.
* *The Magic Handoff:* Once `sab_df` is built, immediately pass it to the parent class by calling: `self._apply_universal_kinematics(sab_df, diff, integ, temp, mass_amu, **kwargs)`. The parent class handles all the multi-$E_{in}$ loops, angular distributions, and ratios automatically.





---

## 5. AI Prompt Instructions for Generating a New Backend

*(To use this guide with an LLM, copy this entire document and append the following prompt):*

**Prompt:**
"I need to integrate a new backend called **[INSERT BACKEND NAME HERE]** into this architecture.
Based on the exact rules, constraints, and class hierarchies defined in the guide above, please generate the complete Python code for the following three files:

1. The Engine dataclass.
2. The Runner class. If the backend already has reusable execution support in `processing`, the Runner must adapt to that support rather than launching the executable itself. If no reusable Processing backend exists yet, add that execution capability to `processing.backends` first and keep the Analyzer Runner thin.
3. The Parser class (ensure it inherits from `BaseTslParser`, relies on `thermodynamics.py` for scalars, and delegates the `sab_df` matrix to `_apply_universal_kinematics`).

Please use standard placeholder logic (like `pass` or basic dictionary navigation) for the highly specific backend file-reading, but ensure the structural interfaces, kwargs passing, and typing exactly match the framework's requirements."
---

## 6. Backend Symmetry: NCrystal and NJOY

Analyzer keeps the same three-part structure for every backend:


## Solid NCrystal Analyzer execution modes

For the built-in NCrystal runner and parser, ensemble execution resolves
native initialization requirements before dispatch. The default selective
mode requests only the observables needed by the parser, including its
default flags. Use `runner_kwargs={"solid_analysis_mode": "legacy", ...}`
to preserve the full legacy state or `"direct"` to remove ENDF-oriented
initialization while retaining all native material and component handles.

Direct runner execution without prepared options, custom runners and custom
parsers retain the legacy state by default. Explicit opt-in is possible
through `prepare_analysis`. Unsupported native versions and materials use
the legacy path even when an optimized mode is requested. An optimized
state has `nuc_data=None`; its optional effective temperature is carried
separately. The parser still reads MSD from the native Info object and uses
the original Core and backend VDOS arrays for its existing calculations.

## NCrystal source-spaced kernel handoff

`NCrystalEngine.energy_grid` and `.pdos` preserve the full Core spectrum for
thermodynamic integrations. NCrystal's direct VDOS kernel functions (`extractGn`
and `extractKnl`) instead consume `.backend_energy_grid` and `.backend_pdos`,
forwarded from the original, atom-specific NCMAT serializer in Processing.
This avoids reintroducing Core's artificially fine Debye spacing or `E=0` in
the NCrystal VDOS-to-kernel API. The parser validates but never resamples this
format-specific grid or performs file I/O. Manually constructed engines without
these optional backend arrays remain supported when their own grids are
already valid for NCrystal.


### Opt-in NJOY spectrum-only thermodynamics

For the standard `NjoyRunner` and `NjoyParser` pair, explicitly request:

```python
analyzer.compute(
    runner_kwargs={"skip_native_thermodynamics": True},
    parser_kwargs={
        "calc_thermodynamics": True,
        "calc_xs_total": False,
        "calc_xs_inelastic": False,
        "calc_xs_elastic": False,
    },
)
```

All scattering-law and derived-observable flags must remain disabled.
The runner retains the normal source initialization, LEAPR serialization,
temperature/material checks and deck construction, but skips NJOY execution
and ENDF output parsing. Thermodynamics still use the same sampled spectrum,
temperature, mass and scalar kernels. Each result records
`njoy_native_executed=False` and `thermodynamics_source="sampled_vdos"`.
This is not a native NJOY validation: failures detectable only by running
NJOY are not checked. Native output trees and stdout are absent. The default,
unprepared `runner.execute` calls, custom runner/parser types, and requests
for scattering data retain the original native execution path.

### Opt-in NJOY LEAPR-only scattering-law analysis

For the built-in NJOY runner/parser pair, use:

```python
analyzer.compute(
    runner_kwargs={"leapr_only_analysis": True, "selective_endf": True},
    parser_kwargs={
        "calc_sab": True,
        "calc_xs_total": False,
        "calc_xs_inelastic": False,
        "calc_xs_elastic": False,
    },
)
```

The same sample-specific LEAPR module writes tape24, but neutron preprocessing
and THERMR are not executed. The existing MF7 decoder, derived kinematics and
optional spectrum thermodynamics are unchanged. The three native cross-section
flags must explicitly be false; at least one supported MF7 observable must be
requested. Defaults, custom adapters and unknown enabled calculation flags
retain the complete native path. Results record `njoy_native_executed=True`
and `njoy_thermr_executed=False`; no THERMR tape or MF3 cross sections exist.
Source and Python deck validation are retained, but validation that requires
the omitted native modules is not performed. NJOY-01 remains independently
opt-in through `skip_native_thermodynamics`. ACE generation is unchanged.

### Opt-in compiled reference evaluation parsing

Pass `compiled_base_endf=True` when constructing `NjoyRunner` (or
`NjoyProcessor` for direct transient-analysis use). This uses the shared
`make_endf_parser()` full-tape parser to read the reference neutron evaluation
and extract MF1/MT451 MAT. It does not replace full parsing with a header
scan or cache file contents. The same source files, decks and native outputs
are used; parsing of generated tapes is unchanged. This option is independent
of both output-driven execution reductions.

The compiled parser requires control-record validation support; the shared
factory falls back to Python only when the compiled implementation is
unavailable at construction. Parse errors propagate without retry.
Compiled validation may reject records that the legacy Python parser accepts.
The legacy constructor default remains unchanged.

### Opt-in compiled MF7 output parsing

Construct `NjoyRunner` with `compiled_mf7_output=True` and request
`selective_endf=True` through Analyzer runner options. When the selected
sections are MF7/MT2 and MF7/MT4, the shared strict compiled parser decodes
all of tape24, then the existing MF7 filter retains only those sections.
Full decoding is intentional: strict selective decoding is incompatible
with some generated ENDF records in endf-parserpy 0.14.3.

The legacy default, nonselective requests, MT2-only requests and tape26
MF3 decoding continue to use Python. If the compiled factory falls back at
construction, the legacy selective path is retained; strict parse errors
are never retried. The policy is independent of `compiled_base_endf` and
both native execution reductions. No native decks or physics change.

## NJOY MF7/MT4 representation contract

`NjoyParser` reads **LASYM** and **LLN** from the produced MF7/MT4 ENDF
section, not from the LEAPR Card 4 request. Missing or unsupported output
flags are errors rather than implicit assumptions. `LLN=1` means natural
logarithm of S in the ENDF-6 format; the decoded values must be finite and
nonnegative.

`analyzer.physics.kinematics.decode_njoy_mf7_sab()` produces the full
**physical**, non-symmetric, signed-beta S before the universal kinematic
handoff. For `LASYM=0`, the symmetric compact S values at b>0 are mapped
to negative beta with `exp(+b/2)` and positive beta with `exp(-b/2)`;
zero is copied once. For `LASYM=1`, both signs must already exist and are
retained unchanged. Preserve all native coordinates and do not interpolate,
sort, merge or re-apply detailed balance. The generic `canonicalize_sab()`
is deliberately kept backward-compatible for non-MF7 callers.

Tests: `tests/test_analyzer/test_njoy_mf7_representation.py`.

## Captured NCrystal liquid kernels

`NCrystalRunner` dispatches files containing `@CUSTOM_LIQUIDS` to
`processing.backends.ncrystal_liquid_analysis.NCrystalLiquidAnalysisProcessor`.
This path does not construct `NuclearData`, run `ncmat2endf`, or regenerate the
liquid scattering law with `extractKnl(vdos=...)`.

The process-local capture adapter must be built once using
`processing.backends.liquid_capture.build.build_capture_library`. The initial
supported ABI is Linux/ELF, unnamespaced **NCrystal 4.4.6**. A future version
requires a separate verified adapter. External packages are never patched.
Pass the resulting library to `NCrystalRunner(liquid_capture_library=...)`.
The original solid constructor and methods remain available.

Processing prepares a transient material using the established VDOS adapter and
`replace_vdos`, preserving the custom liquid settings and unrelated dynamics.
Each sample has a fresh child, bounded timeout and unique sandbox. Only that
child receives `LD_PRELOAD`. The original material is never modified. Results
are loaded into `LiquidAnalysisState` before the sandbox is removed. Analyzer
continues to own ensemble scheduling, identities and aggregation.

The capture contains one per-atom table per custom liquid component. Component
identity is checked against native mass and bound cross section; ambiguous
matches fail, rather than using constructor order. Other components must be
native free gas. Weighted captured-component cross sections plus native free
gas contributions must reconstruct the original material cross section.
`active_species` selects scattering contributions with their **original**
material fractions; the target must remain active. Absorption retains the
existing whole-material convention. Dynamic libraries, source material and
adapter identities are recorded in each `PhysicsData.metadata` dictionary.

At the Parser boundary, alpha is divided by the target/neutron mass ratio.
Signed beta and the unsymmetrized S values are retained unchanged. The shared
kinematics consumes this target-component table; it is not a combined water
kernel. Its differential ordinates retain the existing Analyzer normalization
**per unit target free scattering cross section**. To compare an integrated
kernel to a component's native contribution per material atom, multiply by
that component's free scattering cross section and original atomic fraction.
Metadata records this distinction from the native cross-section outputs.

All existing kinematic flags are available. Incident energies above the
captured `suggested_emax` are rejected for table-derived kinematics; no SCT or
free-gas extension is invented. Within that bound, shared interpolation still
uses zero outside the finite alpha/beta table. Convergence checks remain
necessary for the requested observables. Native cross sections can extend
beyond that table using NCrystal's own backend treatment. Supply the same
`energy_grid` to Runner and Parser when requesting a custom native XS grid.

`Gn` and thermodynamic scalars are explicitly **solid-like VDOS diagnostics**,
computed from the VDOS actually consumed by NCrystal. They are not total liquid
heat capacity, entropy, or diffusive displacement. This path has continuous
SAB/free-gas scattering and reports no discrete coherent/incoherent elastic
channel. The existing kinematic ratios remain those of the selected SAB table.

Multi-incident-energy DataFrames are outer joins of their native grids; absent
coordinates can therefore be NaN. Ensemble aggregation removes those missing
coordinates before alignment, rather than treating them as invalid physics or
fabricating zeros on the source grid.

No MF7 or ACE capability is enabled by this change. Existing export guards stay
in force.

### Bound ensemble analysis memory

Multi-incident-energy aggregation uses a direct stack when every Series has
the same finite, unique float64 coordinate grid and finite float64 values.
The original coordinate orientation and sample order are retained. Mixed,
duplicate, or other coordinate representations keep the general numeric
conversion, duplicate averaging and interpolation path.

```python
analyzer.compute(n_jobs=2, max_in_flight=4, retain_raw=False)
result = analyzer.extract(["thermo", "xs_total"])
```

With `retain_raw=False`, workers keep differential arrays only during
evaluation and return the integral fields needed for aggregate tables.
Standard aggregate outputs, original sample indices, per-sample provenance
and the separate reference remain available. This mode does not retain
individual stochastic `PhysicsData`. Use the default `retain_raw=True` when
you need individual kernels, dynamic structure factors, or cached
`reduce()`. Cached reduction picks a new alignment grid for the selected
samples, so aggregate tables alone are insufficient to reproduce it.

Set parser calculation flags for the observables you need. The scheduling
window bounds queued work, while output tables still scale with the number
of requested samples and grid points.

When using the built-in `NjoyParser`, pass
`runner_kwargs={"selective_endf": True}` to `compute()` to decode only the
LEAPR sections used by the requested observables. For cross sections this
retains MF7/MT2 elastic metadata and leaves MF7/MT4 undecoded. Kernel and
distribution requests also decode MF7/MT4. Custom parsers should continue
using the full tape unless they share these section requirements. Processing
still validates the complete ENDF tape before publishing an MF7 result.

### NJOY batch neutron preprocessing

For the built-in NJOY runner and parser, set
`runner_kwargs={"reuse_neutron_preprocessing": True, ...}` when calling
`EnsembleAnalyzer.compute` to share invariant neutron preprocessing over
stochastic and reference evaluations. Both vibrational and material ensembles
are supported, with isolated per-sample native sandboxes and unchanged
sample ordering. Processing owns the cache context and checks input and deck
identity. Preparation-only, LEAPR-only, single-evaluation, custom-adapter and
default calls keep the existing behavior. The native transcript of an
individual cached evaluation covers its sample-specific tail rather than
repeating the shared preprocessing listing.
