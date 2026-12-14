"""Понижение приоритета ресурсоёмких команд в Windows."""

import ctypes
import os
import sys


def below_normal():
    """Понизить приоритет в Windows, не прерывая команду при отказе ОС."""
    if os.name == "nt":
        try:
            kernel = ctypes.windll.kernel32
            kernel.GetCurrentProcess.restype = ctypes.c_void_p
            kernel.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
            if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000):
                raise ctypes.WinError()
        except OSError as error:
            print(f"Warning: cannot lower process priority: {error}", file=sys.stderr)
