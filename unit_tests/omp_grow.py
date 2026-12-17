"""pytest plugin for test_bmad_openmp: one OpenMP thread for the first test, four after it, as
ImpactX then Wake-T's numba moved the count between Bmad runs on CI."""

from pytao.core import init_libtao

from simba.Codes.Bmad.Bmad import preload_bmad_gsl

from helpers import BMAD_SO

preload_bmad_gsl(BMAD_SO)  # before libtao loads
_set = getattr(init_libtao(BMAD_SO)[0], "omp_set_num_threads", lambda n: None)  # libtao's own OpenMP
_set(1)


def pytest_runtest_teardown(item):
    _set(4)
