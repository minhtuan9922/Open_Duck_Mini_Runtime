"""Keyboard controller for the walk, usable over SSH (no gamepad needed).

Drop-in replacement for XBoxController: get_last_command() returns the same
(last_commands, buttons, left_trigger, right_trigger) tuple.

A terminal does not report key releases, so movement keys work by steps:
each press adds/removes one step of velocity, which is kept until changed.
Press SPACE to stop moving.
"""

import atexit
import os
import select
import sys
import termios
import time
import tty
from threading import Lock, Thread

import numpy as np

from mini_bdx_runtime.buttons import Buttons
from mini_bdx_runtime.xbox_controller import X_RANGE, Y_RANGE, YAW_RANGE

# Number of key presses to go from 0 to max speed
X_STEPS = 3
Y_STEPS = 3
YAW_STEPS = 4

HELP = """
Keyboard control
  w / s     : forward / backward (one step per press)
  a / d     : strafe left / right
  q / e     : turn left / right
  SPACE     : stop moving (all velocities to 0)
  p         : pause / unpause            (A on the xbox controller)
  r         : toggle sprint              (hold LB)
  + / -     : phase frequency offset     (dpad up / down)
  x         : projector on / off         (X)
  b         : play a random sound        (B)
  [ / ]     : left / right antenna up/down (triggers)
  h         : show this help
  Ctrl+C    : quit
"""


def _clip(value, low, high):
    return max(low, min(high, value))


class KeyboardController:
    def __init__(self, command_freq):
        if not sys.stdin.isatty():
            raise RuntimeError(
                "KeyboardController needs an interactive terminal (run the script from an SSH shell)."
            )

        self.command_freq = command_freq
        self.lock = Lock()

        self.x_step = X_RANGE[1] / X_STEPS
        self.y_step = Y_RANGE[1] / Y_STEPS
        self.yaw_step = YAW_RANGE[1] / YAW_STEPS

        self.lin_vel_x = 0.0
        self.lin_vel_y = 0.0
        self.ang_vel = 0.0
        self.sprint = False
        self.left_trigger = 0.0
        self.right_trigger = 0.0

        # one-shot presses waiting to be consumed by get_last_command()
        self.pending = set()

        self.buttons = Buttons()

        # cbreak: read keys one by one without Enter, Ctrl+C still raises KeyboardInterrupt
        self.fd = sys.stdin.fileno()
        self.old_term = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        atexit.register(self.restore_terminal)

        print(HELP)
        Thread(target=self.keys_worker, daemon=True).start()

    def restore_terminal(self):
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old_term)

    def keys_worker(self):
        while True:
            ready, _, _ = select.select([self.fd], [], [], 0.1)
            if ready:
                # read raw bytes: sys.stdin.read() would buffer keys that select() can't see
                data = os.read(self.fd, 64)
                for key in data.decode(errors="ignore"):
                    self.handle_key(key)

    def handle_key(self, key):
        key = key.lower()
        changed = True
        with self.lock:
            if key == "w":
                self.lin_vel_x += self.x_step
            elif key == "s":
                self.lin_vel_x -= self.x_step
            elif key == "a":
                self.lin_vel_y += self.y_step
            elif key == "d":
                self.lin_vel_y -= self.y_step
            elif key == "q":
                self.ang_vel += self.yaw_step
            elif key == "e":
                self.ang_vel -= self.yaw_step
            elif key == " ":
                self.lin_vel_x = self.lin_vel_y = self.ang_vel = 0.0
            elif key == "r":
                self.sprint = not self.sprint
            elif key == "[":
                self.left_trigger = 0.0 if self.left_trigger else 1.0
            elif key == "]":
                self.right_trigger = 0.0 if self.right_trigger else 1.0
            elif key == "p":
                self.pending.add("A")
                changed = False
            elif key == "x":
                self.pending.add("X")
                changed = False
            elif key == "b":
                self.pending.add("B")
                changed = False
            elif key in ("+", "="):
                self.pending.add("dpad_up")
                changed = False
            elif key in ("-", "_"):
                self.pending.add("dpad_down")
                changed = False
            elif key == "h":
                print(HELP)
                changed = False
            else:
                changed = False

            self.lin_vel_x = _clip(self.lin_vel_x, X_RANGE[0], X_RANGE[1])
            self.lin_vel_y = _clip(self.lin_vel_y, Y_RANGE[0], Y_RANGE[1])
            self.ang_vel = _clip(self.ang_vel, YAW_RANGE[0], YAW_RANGE[1])

            # snap tiny float residues to 0
            for name in ("lin_vel_x", "lin_vel_y", "ang_vel"):
                if abs(getattr(self, name)) < 1e-6:
                    setattr(self, name, 0.0)

            if changed:
                print(
                    f"vx={self.lin_vel_x:+.3f} vy={self.lin_vel_y:+.3f} "
                    f"yaw={self.ang_vel:+.2f} sprint={'on' if self.sprint else 'off'}"
                )

    def get_last_command(self):
        with self.lock:
            last_commands = np.around(
                [self.lin_vel_x, self.lin_vel_y, self.ang_vel, 0.0, 0.0, 0.0, 0.0], 3
            )
            pending = self.pending
            self.pending = set()
            sprint = self.sprint
            left_trigger = self.left_trigger
            right_trigger = self.right_trigger

        # A key press is a short pulse: pressed on this call, released on the next one
        self.buttons.update(
            "A" in pending,
            "B" in pending,
            "X" in pending,
            False,  # Y (head control) is not exposed, it can break the head
            sprint,
            False,
            "dpad_up" in pending,
            "dpad_down" in pending,
        )

        return last_commands, self.buttons, left_trigger, right_trigger


if __name__ == "__main__":
    controller = KeyboardController(20)
    try:
        while True:
            cmds, buttons, lt, rt = controller.get_last_command()
            if buttons.A.triggered:
                print("A (pause) triggered")
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
