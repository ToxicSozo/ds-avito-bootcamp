"""Ограничение нагрузки и настройка дочерних процессов."""

import ctypes
import os

THREAD_VARIABLES = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS",
)


def below_normal():
    """Понизить приоритет текущего процесса в Windows."""
    if os.name == "nt":
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
        if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000):
            raise ctypes.WinError()


def child_environment():
    """Вернуть копию окружения с одним потоком численных библиотек."""
    environment = os.environ.copy()
    environment.update({name: "1" for name in THREAD_VARIABLES})
    environment["PYTHONUTF8"] = "1"
    return environment
