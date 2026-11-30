"""Windows 11: let long computations run at full speed.

Windows 11 may treat a long-running process without a focused window (a worker that trains or
evaluates in the background, e.g. overnight) as low-priority work ("EcoQoS") and run it only on
the CPU's slower efficiency cores. Measured on the thesis laptop (i7-13620H: 6 performance and
4 efficiency cores): 6 background workers all ran on the 4 efficiency cores while the
performance cores were idle, about 4x slower than after this call.

disable_power_throttling() asks Windows not to throttle the calling process (the documented
SetProcessInformation call with ProcessPowerThrottling). Each process has to call it itself;
on other systems it does nothing.
https://learn.microsoft.com/windows/win32/api/processthreadsapi/nf-processthreadsapi-setprocessinformation
"""

import ctypes
import sys
from ctypes import wintypes

_PROCESS_POWER_THROTTLING = 4  # the ProcessPowerThrottling value of PROCESS_INFORMATION_CLASS
_EXECUTION_SPEED = 0x1  # PROCESS_POWER_THROTTLING_EXECUTION_SPEED


class _ThrottlingState(ctypes.Structure):
    """PROCESS_POWER_THROTTLING_STATE from the Windows API."""

    _fields_ = [
        ("Version", wintypes.ULONG),
        ("ControlMask", wintypes.ULONG),  # which kinds of throttling this call decides about
        ("StateMask", wintypes.ULONG),  # for each of them: 1 = throttle, 0 = never throttle
    ]


def disable_power_throttling() -> bool:
    """True if Windows accepted the request; False on other systems."""
    if sys.platform != "win32":
        return False
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetProcessInformation.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    kernel32.SetProcessInformation.restype = wintypes.BOOL
    state = _ThrottlingState(Version=1, ControlMask=_EXECUTION_SPEED, StateMask=0)
    accepted = kernel32.SetProcessInformation(
        kernel32.GetCurrentProcess(),
        _PROCESS_POWER_THROTTLING,
        ctypes.byref(state),
        ctypes.sizeof(state),
    )
    return bool(accepted)
