"""Check the notebook and native test runtime from the mounted checkout."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

from NCrystal.plugins import browsePlugins

from processing.backends import njoy_processor


def main():
    """Check checkout imports, the Liquids plugin, and native NJOY LEAPR."""
    checkout = Path.cwd().resolve()
    source = checkout / "processing/backends/njoy_processor.py"
    if Path(njoy_processor.__file__).resolve() != source:
        raise RuntimeError("The NJOY processor was imported outside the checkout.")
    if "Liquids" not in {name for name, _, _ in browsePlugins()}:
        raise RuntimeError("NCrystal did not load the Liquids plugin.")

    deck = Path("tests/fixtures/input_2.leapr").read_text(encoding="ascii")
    with TemporaryDirectory() as directory:
        output = Path(directory) / "graphite.endf"
        processor = njoy_processor.NjoyProcessor(njoy_exec=os.environ["TARA_NJOY_EXEC"], temp_dir=directory)
        processor.execute_leapr(deck, str(output))
        if not output.is_file() or output.stat().st_size == 0:
            raise RuntimeError("NJOY LEAPR produced no thermal scattering table")


if __name__ == "__main__":
    main()
