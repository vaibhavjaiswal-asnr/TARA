"""Regression coverage for installations without a plotting backend."""

from pathlib import Path
import subprocess
import sys


def test_processing_imports_without_matplotlib():
    """Import both workflow modules and Processing with Matplotlib unavailable."""
    code = """
import sys

sys.modules["matplotlib"] = None

import input_output.leapr.workflows
import input_output.ncrystal.workflows
import processing.backends.njoy_processor
import processing.backends.ncrystal_processor
"""
    root = Path(__file__).resolve().parents[2]
    subprocess.run([sys.executable, "-c", code], cwd=root, check=True)
