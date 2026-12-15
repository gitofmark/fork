from subedar_vision import platform_info as pi_mod
from subedar_vision.platform_info import get_platform_info, is_pi5_model


def test_is_pi5_model_variants():
    assert is_pi5_model("Raspberry Pi 5 Model B Rev 1.0")
    assert is_pi5_model("Raspberry Pi 500 Rev 1.0")
    assert is_pi5_model("Raspberry Pi Compute Module 5 Rev 1.0")
    assert not is_pi5_model("Raspberry Pi 4 Model B Rev 1.4")
    assert not is_pi5_model("Raspberry Pi Zero 2 W Rev 1.0")
    assert not is_pi5_model(None)


def test_platform_info_on_current_machine():
    info = get_platform_info()
    assert info.system  # e.g. "Linux"
    assert info.machine  # e.g. "x86_64"
    assert info.is_windows == (pi_mod.os.name == "nt")
    # The test sandbox is a normal Linux x86_64 machine, not a Pi.
    if info.is_linux and info.machine in ("x86_64", "AMD64"):
        assert info.is_raspberry_pi is False
        assert info.pi_model is None


def test_platform_info_simulated_pi5(monkeypatch):
    monkeypatch.setattr(pi_mod, "_read_pi_model", lambda: "Raspberry Pi 5 Model B Rev 1.0")
    pi_mod.get_platform_info.cache_clear()
    info = get_platform_info()
    assert info.is_raspberry_pi is True
    assert info.is_pi5 is True
    assert "Raspberry Pi 5" in info.describe()


def test_platform_info_simulated_windows(monkeypatch):
    monkeypatch.setattr(pi_mod, "_read_pi_model", lambda: None)
    monkeypatch.setattr(pi_mod.platform, "system", lambda: "Windows")
    monkeypatch.setattr(pi_mod.os, "name", "nt")
    pi_mod.get_platform_info.cache_clear()
    info = get_platform_info()
    assert info.is_windows is True
    assert info.is_linux is False
    assert info.is_raspberry_pi is False
