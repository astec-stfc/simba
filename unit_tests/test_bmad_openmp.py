"""Bmad tracking survives the process's OpenMP thread count growing between Tao runs."""

import os
import subprocess
import sys

import pytest

from helpers import BMAD_SO


@pytest.mark.skipif(not os.path.exists(BMAD_SO), reason="Bmad libtao not installed")
def test_a_larger_openmp_team_after_the_first_tao_run_does_not_hang():
    """Bmad sizes its per-thread random states at its first draw; a larger team later read past them
    and looped forever in ``ran_gauss`` (CI hung). In a subprocess, so a regression fails, not hangs."""
    command = [sys.executable, "-m", "pytest", "test_species_tracking.py", "-k", "bmad",
               "-p", "omp_grow", "-p", "no:cacheprovider", "-q"]
    try:
        run = subprocess.run(command, cwd=os.path.dirname(__file__), capture_output=True, text=True,
                             timeout=300)
    except subprocess.TimeoutExpired:
        pytest.fail("Bmad hung once the OpenMP thread count grew")
    assert run.returncode == 0, run.stdout[-3000:]
