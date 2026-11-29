import sys

from gesture_bc.utils.power import disable_power_throttling


def test_windows_accepts_the_request_and_other_systems_ignore_it():
    assert disable_power_throttling() == (sys.platform == "win32")
