import sys
import types

import pytest

from subedar_vision.config import GPIOConfig
from subedar_vision.gpio import (
    LGPIOBackend,
    MockGPIO,
    angle_to_pulse_us,
    create_backend,
)
from subedar_vision.gpio.base import GPIOInterface
from subedar_vision.gpio.factory import (
    gpio_backend_candidates,
    normalize_gpio_backend,
    requested_gpio_backend,
)
from subedar_vision.gpio import lgpio_backend as lgpio_mod
from subedar_vision import platform_info as pi_mod


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
class RecordingBackend:
    """Minimal custom backend to test GPIOInterface wiring."""

    name = "recording"

    def __init__(self):
        self.calls = []
        self.levels = {}
        self.pulses = {}

    def setup(self):
        self.calls.append(("setup",))

    def write(self, pin, level):
        self.calls.append(("write", pin, level))
        self.levels[pin] = 1 if level else 0

    def set_servo_pulse_us(self, pin, pulse_us):
        self.calls.append(("servo", pin, pulse_us))
        self.pulses[pin] = pulse_us

    def cleanup(self):
        self.calls.append(("cleanup",))

    def get_level(self, pin):
        return self.levels.get(pin, 0)


# ---------------------------------------------------------------------------
# Servo math
# ---------------------------------------------------------------------------
def test_angle_to_pulse_us():
    assert angle_to_pulse_us(0) == 500
    assert angle_to_pulse_us(90) == 1500
    assert angle_to_pulse_us(180) == 2500
    assert angle_to_pulse_us(-45) == 500       # clamped low
    assert angle_to_pulse_us(999) == 2500      # clamped high
    assert angle_to_pulse_us(165) == int(round(500 + 165 / 180 * 2000))


# ---------------------------------------------------------------------------
# GPIOInterface with a recording backend
# ---------------------------------------------------------------------------
def test_send_command_sets_only_one_motor_pin_high():
    backend = RecordingBackend()
    gpio = GPIOInterface(GPIOConfig(), backend=backend).setup()

    for cmd in ("F", "R", "L", "S", "f", " r ", "l"):
        gpio.send_command(cmd)

    motor_pins = {17, 22, 23, 27}
    # Replay the log: at no point may two motor pins be HIGH together.
    state = dict.fromkeys(motor_pins, 0)
    for call in backend.calls:
        if call[0] == "write" and call[1] in motor_pins:
            state[call[1]] = call[2]
            assert sum(state.values()) <= 1


def test_send_command_rejects_invalid():
    gpio = GPIOInterface(GPIOConfig(), backend=RecordingBackend()).setup()
    with pytest.raises(ValueError):
        gpio.send_command("X")
    with pytest.raises(ValueError):
        gpio.send_command(None)  # type: ignore[arg-type]


def test_repeated_command_is_a_noop():
    backend = RecordingBackend()
    gpio = GPIOInterface(GPIOConfig(), backend=backend).setup()
    gpio.send_command("F")
    n = len(backend.calls)
    gpio.send_command("F")
    assert len(backend.calls) == n
    assert gpio.last_command == "F"


def test_servo_angle_and_stop():
    backend = RecordingBackend()
    gpio = GPIOInterface(GPIOConfig(), backend=backend).setup()
    gpio.set_servo_angle(165)
    assert backend.pulses[18] == angle_to_pulse_us(165)
    assert gpio.last_angle == 165
    gpio.set_servo_angle(999)  # clamped to 180
    assert backend.pulses[18] == 2500
    assert gpio.last_angle == 180
    gpio.set_servo_angle(999)  # duplicate: no new hardware call
    n = len(backend.calls)
    gpio.stop_servo()
    assert len(backend.calls) == n + 1
    assert backend.pulses[18] == 0
    assert gpio.last_angle is None


def test_cleanup_forces_stop_and_is_idempotent():
    backend = RecordingBackend()
    gpio = GPIOInterface(GPIOConfig(), backend=backend).setup()
    gpio.send_command("F")
    gpio.cleanup()
    assert gpio.last_command == "S"
    assert backend.levels[27] == 1
    assert backend.levels[17] == 0 and backend.levels[22] == 0 and backend.levels[23] == 0
    assert backend.pulses[18] == 0
    assert ("cleanup",) in backend.calls
    n = len(backend.calls)
    gpio.cleanup()  # second call does nothing
    assert len(backend.calls) == n


def test_context_manager():
    backend = RecordingBackend()
    with GPIOInterface(GPIOConfig(), backend=backend) as gpio:
        assert gpio.initialized
        gpio.send_command("L")
    assert not gpio.initialized
    assert backend.calls[-1] == ("cleanup",)


# ---------------------------------------------------------------------------
# Mock backend
# ---------------------------------------------------------------------------
def test_mock_gpio_tracks_state():
    cfg = GPIOConfig()
    mock = MockGPIO(cfg)
    mock.setup()
    assert mock.get_level(cfg.pin_forward) == 0
    mock.write(cfg.pin_forward, 1)
    assert mock.get_level(cfg.pin_forward) == 1
    mock.set_servo_pulse_us(cfg.pin_servo, 1500)
    assert mock.get_pulse_us(cfg.pin_servo) == 1500
    mock.cleanup()
    mock.cleanup()  # idempotent


def test_gpio_interface_with_mock_backend_end_to_end():
    with GPIOInterface(GPIOConfig(), backend=MockGPIO()) as gpio:
        gpio.send_command("F")
        assert gpio.pin_levels() == {"F": 1, "R": 0, "L": 0, "S": 0}
        gpio.send_command("R")
        assert gpio.pin_levels() == {"F": 0, "R": 1, "L": 0, "S": 0}
        gpio.set_servo_angle(90)
        assert gpio.backend.get_pulse_us(18) == 1500
    assert gpio.pin_levels() == {"F": 0, "R": 0, "L": 0, "S": 1}


# ---------------------------------------------------------------------------
# Factory / backend selection
# ---------------------------------------------------------------------------
def test_normalize_gpio_backend():
    assert normalize_gpio_backend("auto") == "auto"
    assert normalize_gpio_backend("MOCK") == "mock"
    assert normalize_gpio_backend("sim") == "mock"
    assert normalize_gpio_backend(None) == "auto"
    # the pigpio / RPi.GPIO backend was removed: those names are now rejected
    with pytest.raises(ValueError):
        normalize_gpio_backend("rpi")
    with pytest.raises(ValueError):
        normalize_gpio_backend("arduino")


def test_candidates_on_non_pi_linux_without_gpiochips(monkeypatch):
    monkeypatch.setattr(pi_mod, "_read_pi_model", lambda: None)
    monkeypatch.setattr(lgpio_mod, "discover_gpiochip_numbers", lambda: [])
    pi_mod.get_platform_info.cache_clear()
    assert gpio_backend_candidates(GPIOConfig()) == ["mock"]


def test_candidates_on_raspberry_pi(monkeypatch):
    monkeypatch.setattr(pi_mod, "_read_pi_model", lambda: "Raspberry Pi 5 Model B Rev 1.0")
    pi_mod.get_platform_info.cache_clear()
    assert gpio_backend_candidates(GPIOConfig()) == ["lgpio", "mock"]


def test_candidates_on_windows(monkeypatch):
    monkeypatch.setattr(pi_mod, "_read_pi_model", lambda: None)
    monkeypatch.setattr(pi_mod.platform, "system", lambda: "Windows")
    monkeypatch.setattr(pi_mod.os, "name", "nt")
    pi_mod.get_platform_info.cache_clear()
    assert gpio_backend_candidates(GPIOConfig()) == ["mock"]


def test_explicit_backend_and_env_override(monkeypatch):
    assert gpio_backend_candidates(GPIOConfig(backend="lgpio")) == ["lgpio"]
    monkeypatch.setenv("SUBEDAR_GPIO_BACKEND", "lgpio")
    assert requested_gpio_backend(GPIOConfig()) == "lgpio"
    assert gpio_backend_candidates(GPIOConfig()) == ["lgpio"]
    monkeypatch.setenv("SUBEDAR_GPIO_BACKEND", "mock")
    assert gpio_backend_candidates(GPIOConfig()) == ["mock"]


def test_create_backend_falls_back_to_mock_when_hardware_missing(monkeypatch):
    monkeypatch.setattr(pi_mod, "_read_pi_model", lambda: "Raspberry Pi 4 Model B Rev 1.4")
    pi_mod.get_platform_info.cache_clear()
    monkeypatch.setitem(sys.modules, "lgpio", None)  # simulate "not installed"
    monkeypatch.setitem(sys.modules, "RPi", None)
    backend = create_backend(GPIOConfig())
    assert backend.name == "mock"


def test_create_backend_uses_explicit_mock(monkeypatch):
    backend = create_backend(GPIOConfig(backend="mock"))
    assert isinstance(backend, MockGPIO)
    # and the interface setup() reuses it
    gpio = GPIOInterface(GPIOConfig(backend="mock"), backend=backend).setup()
    assert gpio.backend_name == "mock"


def test_create_backend_unknown_hardware_still_returns_backend(monkeypatch):
    monkeypatch.setitem(sys.modules, "lgpio", None)
    backend = create_backend(GPIOConfig(backend="lgpio"))
    # requested hardware backend unavailable -> simulation fallback (never crash)
    assert backend.name == "mock"


# ---------------------------------------------------------------------------
# lgpio backend with a fake lgpio module
# ---------------------------------------------------------------------------
class FakeLGPIO(types.ModuleType):
    def __init__(self):
        super().__init__("lgpio")
        self.calls = []
        self.next_handle = 7

    def gpiochip_open(self, chip):
        self.calls.append(("gpiochip_open", chip))
        return self.next_handle

    def gpiochip_close(self, handle):
        self.calls.append(("gpiochip_close", handle))
        return 0

    def gpio_claim_output(self, handle, pin, level=0):
        self.calls.append(("gpio_claim_output", handle, pin, level))
        return 0

    def gpio_write(self, handle, pin, level):
        self.calls.append(("gpio_write", handle, pin, level))
        return 0

    def gpio_free(self, handle, pin):
        self.calls.append(("gpio_free", handle, pin))
        return 0

    def tx_servo(self, handle, pin, pulse_width, servo_frequency=50):
        self.calls.append(("tx_servo", handle, pin, pulse_width, servo_frequency))
        return 0

    def error_text(self, code):
        return f"err {code}"


def test_lgpio_backend_full_cycle(monkeypatch):
    fake = FakeLGPIO()
    monkeypatch.setitem(sys.modules, "lgpio", fake)
    cfg = GPIOConfig()
    backend = LGPIOBackend(cfg, chip=0)
    backend.setup()

    assert ("gpiochip_open", 0) in fake.calls
    claimed = [c[2] for c in fake.calls if c[0] == "gpio_claim_output"]
    assert claimed == [17, 22, 23, 27, 18]

    gpio = GPIOInterface(cfg, backend=backend)
    gpio._initialized = True  # backend was set up directly
    gpio.send_command("R")
    writes = [c for c in fake.calls if c[0] == "gpio_write"]
    assert writes[-1] == ("gpio_write", 7, 22, 1)
    # all other motor pins were written LOW immediately before
    assert all(w[3] == 0 for w in writes[:-1])

    gpio.set_servo_angle(180)
    servo_calls = [c for c in fake.calls if c[0] == "tx_servo"]
    assert servo_calls[-1] == ("tx_servo", 7, 18, 2500, 50)

    gpio.cleanup()
    assert ("tx_servo", 7, 18, 0, 50) in fake.calls
    assert ("gpiochip_close", 7) in fake.calls
    freed = sorted(c[2] for c in fake.calls if c[0] == "gpio_free")
    assert freed == [17, 18, 22, 23, 27]


def test_lgpio_backend_requires_setup(monkeypatch):
    fake = FakeLGPIO()
    monkeypatch.setitem(sys.modules, "lgpio", fake)
    backend = LGPIOBackend(GPIOConfig(), chip=0)
    with pytest.raises(RuntimeError):
        backend.write(17, 1)
    with pytest.raises(RuntimeError):
        backend.set_servo_pulse_us(18, 1500)


def test_lgpio_backend_propagates_errors(monkeypatch):
    class Failing(FakeLGPIO):
        def gpiochip_open(self, chip):
            return -1

    fake = Failing()
    monkeypatch.setitem(sys.modules, "lgpio", fake)
    backend = LGPIOBackend(GPIOConfig(), chip=0)
    with pytest.raises(RuntimeError, match="gpiochip0"):
        backend.setup()


def test_lgpio_backend_without_lgpio_installed(monkeypatch):
    monkeypatch.setitem(sys.modules, "lgpio", None)
    backend = LGPIOBackend(GPIOConfig(), chip=0)
    with pytest.raises(ImportError):
        backend.setup()


# ---------------------------------------------------------------------------
# gpiochip discovery helpers
# ---------------------------------------------------------------------------
def test_order_chip_candidates_prefers_pi_labels(monkeypatch):
    labels = {
        "/sys/class/gpio/gpiochip0/label": "gpio-brcmstb@107d508500",
        "/sys/class/gpio/gpiochip4/label": "pinctrl-rp1",
    }
    monkeypatch.setattr(
        lgpio_mod,
        "_read_sysfs_chip_label",
        lambda path: labels.get(path, ""),
    )
    assert lgpio_mod.order_chip_candidates([0, 4]) == [4, 0]
    assert lgpio_mod.order_chip_candidates([0]) == [0]
    assert lgpio_mod.order_chip_candidates([]) == []


def test_resolve_gpiochip_env_override(monkeypatch):
    monkeypatch.setenv("SUBEDAR_GPIOCHIP", "4")
    assert lgpio_mod.resolve_gpiochip_number() == 4
    monkeypatch.delenv("SUBEDAR_GPIOCHIP")
    monkeypatch.setenv("RPI_LGPIO_CHIP", "0")
    assert lgpio_mod.resolve_gpiochip_number() == 0


def test_resolve_gpiochip_none_without_devices(monkeypatch):
    monkeypatch.delenv("SUBEDAR_GPIOCHIP", raising=False)
    monkeypatch.delenv("RPI_LGPIO_CHIP", raising=False)
    monkeypatch.setattr(lgpio_mod, "discover_gpiochip_numbers", lambda: [])
    assert lgpio_mod.resolve_gpiochip_number() is None


def test_discover_gpiochip_numbers_parses_glob(monkeypatch):
    monkeypatch.setattr(
        lgpio_mod.glob,
        "glob",
        lambda pattern: ["/dev/gpiochip0", "/dev/gpiochip4", "/dev/gpiochip0", "/dev/gpiochipX"],
    )
    assert lgpio_mod.discover_gpiochip_numbers() == [0, 4]
