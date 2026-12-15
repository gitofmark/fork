
from subedar_vision.config import ControlConfig
from subedar_vision.control import MotorCommandMapper, decision_from_follower
from subedar_vision.vision.state import TrackingState


def test_straight_ahead():
    mapper = MotorCommandMapper(ControlConfig(steer_threshold=0.3, steer_release_threshold=0.18))
    d = mapper.decide(0.0, line_lost=False, now_s=0.0)
    assert d.command == "F"
    assert d.line_lost is False and d.stop_reason is None


def test_turn_thresholds():
    mapper = MotorCommandMapper(ControlConfig(steer_threshold=0.3, steer_release_threshold=0.18))
    assert mapper.decide(0.35, False, 0.0).command == "R"
    mapper.reset()
    assert mapper.decide(-0.35, False, 0.0).command == "L"


def test_hysteresis_holds_previous_turn_command():
    mapper = MotorCommandMapper(ControlConfig(steer_threshold=0.3, steer_release_threshold=0.18))
    assert mapper.decide(0.35, False, 0.0).command == "R"
    # steering settles in the hysteresis band: stays R
    assert mapper.decide(0.24, False, 0.1).command == "R"
    # drops below the release threshold: back to forward
    assert mapper.decide(0.10, False, 0.2).command == "F"


def test_lost_line_reuses_last_turn_then_stops_after_timeout():
    cfg = ControlConfig(lost_timeout_s=1.0)
    mapper = MotorCommandMapper(cfg)
    mapper.decide(0.5, False, 0.0)  # turning right
    d1 = mapper.decide(0.0, True, 0.2)
    assert d1.command == "R" and d1.line_lost is True and d1.stop_reason is None
    d2 = mapper.decide(0.0, True, 0.5)  # still within timeout
    assert d2.command == "R"
    d3 = mapper.decide(0.0, True, 1.2)  # timeout reached
    assert d3.command == "S"
    assert d3.stop_reason == "line lost timeout"


def test_lost_line_without_turn_history_goes_forward():
    mapper = MotorCommandMapper(ControlConfig(lost_timeout_s=2.0))
    d = mapper.decide(0.0, True, 0.0)
    assert d.command == "F"
    assert d.line_lost is True


def test_lost_timeout_disabled_never_stops():
    mapper = MotorCommandMapper(ControlConfig(lost_timeout_s=0.0))
    mapper.decide(0.5, False, 0.0)
    for t in (10.0, 99.0, 1000.0):
        d = mapper.decide(0.0, True, t)
        assert d.command == "R"


def test_recovers_after_line_found_again():
    mapper = MotorCommandMapper(ControlConfig(lost_timeout_s=0.5))
    mapper.decide(0.5, False, 0.0)
    assert mapper.decide(0.0, True, 0.6).command == "S"
    # line is visible again -> straight ahead, timeout state cleared
    d = mapper.decide(0.0, False, 0.7)
    assert d.command == "F" and d.line_lost is False
    # lost again starts a fresh timeout window
    d2 = mapper.decide(0.0, True, 0.8)
    assert d2.command != "S"


def test_decision_from_follower_helper():
    mapper = MotorCommandMapper(ControlConfig())
    state = TrackingState.for_slices(6)
    assert decision_from_follower(mapper, 0.0, state, 0.0).command == "F"
    state.in_recovery = True
    assert decision_from_follower(mapper, 0.0, state, 0.1).line_lost is True


def test_reset_clears_state():
    mapper = MotorCommandMapper(ControlConfig(steer_threshold=0.3, steer_release_threshold=0.18))
    mapper.decide(0.5, False, 0.0)
    mapper.decide(0.0, True, 0.1)  # starts lost timer
    mapper.reset()
    # after reset the old lost timer is gone
    d = mapper.decide(0.0, True, 0.2)
    assert d.stop_reason is None
