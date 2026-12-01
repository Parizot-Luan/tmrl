# standard library imports
import platform

if platform.system() in ("Windows", "Linux"):

    import math
    import os
    import time

    _TRIGGER_THRESHOLD = float(os.environ.get("TMRL_TRIGGER_THRESHOLD", "0.05"))
    _BRAKE_THRESHOLD = float(os.environ.get("TMRL_BRAKE_THRESHOLD", str(_TRIGGER_THRESHOLD)))
    _STEER_SCALE = float(os.environ.get("TMRL_STEER_SCALE", "1.10"))
    _STEER_DEADZONE = float(os.environ.get("TMRL_STEER_DEADZONE", "0.0"))
    _STEER_EXPONENT = float(os.environ.get("TMRL_STEER_EXPONENT", "1.12"))
    _STEER_SMOOTHING = min(max(float(os.environ.get("TMRL_STEER_SMOOTHING", "0.0")), 0.0), 0.95)
    _PEDAL_PRIORITY = os.environ.get("TMRL_PEDAL_PRIORITY", "none").strip().lower()
    _last_steer = 0.0

    def _digital_trigger(value, threshold):
        return 1.0 if value > threshold else 0.0

    def control_gamepad(gamepad, control):
        assert all(-1.0 <= c <= 1.0 for c in control), "This function accepts only controls between -1.0 and 1.0"
        gas = _digital_trigger(control[0], _TRIGGER_THRESHOLD)
        brake = _digital_trigger(control[1], _BRAKE_THRESHOLD)
        if _PEDAL_PRIORITY == "brake" and brake > 0.0:
            gas = 0.0
        elif _PEDAL_PRIORITY == "gas" and gas > 0.0:
            brake = 0.0
        gamepad.right_trigger_float(value_float=gas)
        gamepad.left_trigger_float(value_float=brake)
        steer = control[2] * _STEER_SCALE
        if _STEER_EXPONENT != 1.0:
            steer = math.copysign(abs(steer) ** _STEER_EXPONENT, steer)
        if abs(steer) < _STEER_DEADZONE:
            steer = 0.0
        if _STEER_SMOOTHING > 0.0:
            global _last_steer
            steer = _STEER_SMOOTHING * _last_steer + (1.0 - _STEER_SMOOTHING) * steer
            _last_steer = steer
        steer = max(-1.0, min(1.0, steer))
        gamepad.left_joystick_float(steer, 0.0)  # turn
        gamepad.update()

    def gamepad_reset(gamepad):
        global _last_steer
        _last_steer = 0.0
        gamepad.reset()
        gamepad.press_button(button=0x2000)  # press B button
        gamepad.update()
        time.sleep(0.1)
        gamepad.release_button(button=0x2000)  # release B button
        gamepad.update()

    def gamepad_save_replay_tm20(gamepad):
        time.sleep(5.0)
        gamepad.reset()
        gamepad.press_button(0x0002)  # dpad down
        gamepad.update()
        time.sleep(0.1)
        gamepad.release_button(0x0002)  # dpad down
        gamepad.update()
        time.sleep(0.2)
        gamepad.press_button(0x1000)  # A
        gamepad.update()
        time.sleep(0.1)
        gamepad.release_button(0x1000)  # A
        gamepad.update()
        time.sleep(0.2)
        gamepad.press_button(0x0001)  # dpad up
        gamepad.update()
        time.sleep(0.1)
        gamepad.release_button(0x0001)  # dpad up
        gamepad.update()
        time.sleep(0.2)
        gamepad.press_button(0x1000)  # A
        gamepad.update()
        time.sleep(0.1)
        gamepad.release_button(0x1000)  # A
        gamepad.update()

    def gamepad_close_finish_pop_up_tm20(gamepad):
        gamepad.reset()
        gamepad.press_button(0x1000)  # A
        gamepad.update()
        time.sleep(0.1)
        gamepad.release_button(0x1000)  # A
        gamepad.update()

else:

    def control_gamepad(gamepad, control):
        pass

    def gamepad_reset(gamepad):
        pass

    def gamepad_save_replay_tm20(gamepad):
        pass

    def gamepad_close_finish_pop_up_tm20(gamepad):
        pass
