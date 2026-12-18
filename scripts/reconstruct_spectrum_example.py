"""Write or replay a compact graphite example in separate Python processes."""

import argparse
import json
from pathlib import Path

import numpy as np

from core.config import TaraConfig
from core.data.input_pdos import PhononSpectra
from core.sampler.concrete_samplers import TaraSampler
from input_output.factory import load_file_object


def write_example(path: Path) -> None:
    """Save reference arrays, deterministic settings and a topology block.

    Parameters
    ----------
    path : pathlib.Path
        Destination NPZ path.
    """
    fixture = Path(__file__).resolve().parents[1] / "tests/fixtures/C_sg194_pyrolytic_graphite.ncmat"
    _, pdos = load_file_object(fixture)
    reference = PhononSpectra(pdos)
    config = TaraConfig(
        n_samples=16, max_energy_shift_mev=1.5, max_amplitude_shift_pct=5.0,
        correlation_strategy="random_group", variable_coupling="coupled",
    )
    ensemble = TaraSampler(config, reference, amplitude_method="precise").generate_ensemble()
    block = ensemble.sampling_blocks[0]
    settings = {
        key: getattr(ensemble.generation, key)
        for key in ("amplitude_method", "spatial_method", "freeze_origin",
                    "max_energy_shift_mev", "max_amplitude_shift_pct",
                    "correlation_strategy", "variable_coupling")
    }
    settings["mode"] = "stochastic"
    np.savez_compressed(
        path, settings=json.dumps(settings), reference_energy=reference.energy_grid,
        reference_density=reference.density_values, origin_flag=reference.original_starts_at_zero,
        boundaries=block.boundaries, spatial=block.spatial_multipliers,
    )


def read_example(path: Path) -> None:
    """Reconstruct the physical spectrum for the first stored row.

    Parameters
    ----------
    path : pathlib.Path
        NPZ path previously written by write_example.
    """
    with np.load(path, allow_pickle=False) as stored:
        reference = PhononSpectra.from_standardized(
            stored["reference_energy"], stored["reference_density"],
            original_starts_at_zero=stored["origin_flag"].item(),
        )
        settings = json.loads(stored["settings"].item())
        methods = {key: settings.pop(key) for key in ("amplitude_method", "spatial_method")}
        mode = settings.pop("mode")
        sampler = TaraSampler(TaraConfig(n_samples=0, **settings), reference, **methods)
        result = sampler.reconstruct_batch(
            boundaries=stored["boundaries"], spatial_multipliers=stored["spatial"],
            amplitude_multipliers=None, mode=mode,
        )
    length = result.sample_lengths[0]
    area = np.trapezoid(result.density[0, :length], result.energy_grid[:length])
    print(f"Reconstructed {len(result.sample_lengths)} rows. First area: {area:.16g}.")


def main() -> None:
    """Run the selected phase of the standalone reconstruction example."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("write", "read"))
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    action = write_example if args.action == "write" else read_example
    action(args.file)


if __name__ == "__main__":
    main()
