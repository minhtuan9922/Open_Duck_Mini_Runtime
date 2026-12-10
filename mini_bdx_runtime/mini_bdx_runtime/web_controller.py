"""Web controller: drive the duck from a phone or computer browser.

Starts a small HTTP server (Python standard library only) that serves a page
with two virtual joysticks and buttons. Drop-in replacement for
XBoxController: get_last_command() returns the same
(last_commands, buttons, left_trigger, right_trigger) tuple.

Safety: the page sends its state ~10 times per second. If nothing arrives for
WATCHDOG_S seconds (phone locked, wifi lost, tab closed), movement stops.

There is no authentication: anyone who can reach the robot on the network can
drive it. Only use it on a network you trust (e.g. your phone's hotspot).
"""

import json
import socket
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, Thread

import numpy as np

from mini_bdx_runtime.buttons import Buttons
from mini_bdx_runtime.xbox_controller import (
    HEAD_PITCH_RANGE,
    HEAD_ROLL_RANGE,
    HEAD_YAW_RANGE,
    X_RANGE,
    Y_RANGE,
    YAW_RANGE,
)

WATCHDOG_S = 0.5
# Head offsets (rad) change at most this fast, so a key press or a stick flick
# doesn't snap the head. The head servos are soft (low kp), but this is gentler.
HEAD_RATE_RAD_S = 1.5
# Sign from the page's convention (stick/key up = look up, left = look/tilt left)
# to the joint's. Flip one if the head moves the wrong way.
HEAD_PITCH_SIGN = -1.0  # checked on the robot: the joint's + is look down
HEAD_YAW_SIGN = 1.0
HEAD_ROLL_SIGN = 1.0
PAGE_PATH = Path(__file__).with_name("web_controller.html")
VALID_PRESSES = {"A", "B", "X", "dpad_up", "dpad_down"}


def _page_range(joint_range, sign):
    """A joint range [min, max] seen from the page's side of a +-1 sign flip."""
    return list(joint_range) if sign > 0 else [-joint_range[1], -joint_range[0]]


def _scale(value, value_range):
    """Map a -1..1 stick value to value_range (asymmetric ranges allowed)."""
    value = max(-1.0, min(1.0, float(value)))
    return value * (abs(value_range[1]) if value >= 0 else abs(value_range[0]))


def _local_ip():
    try:
        # No packet is sent: this only asks the OS which interface would be used
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


class WebController:
    def __init__(self, command_freq, port=8080, host="0.0.0.0"):
        self.command_freq = command_freq
        self.lock = Lock()

        # normalized stick values in -1..1
        self.move_x = 0.0  # forward +
        self.move_y = 0.0  # left +
        self.turn = 0.0  # turn left +
        self.sprint = False
        # Head mode, like the Xbox controller's Y mode: the sticks move the head
        # and the robot only steps in place
        self.head_mode = False
        self.head_pitch = 0.0  # look up +
        self.head_yaw = 0.0  # look left +
        self.head_roll = 0.0  # tilt left +
        self.head_out = np.zeros(3)  # rate-limited offsets sent to the robot (rad)
        self.head_out_time = None
        self.left_trigger = 0.0
        self.right_trigger = 0.0
        self.paused_hint = None  # last pause state reported to the page
        self.freq_offset_hint = None  # last phase frequency offset reported to the page

        self.last_state_time = 0.0
        self.pending = set()
        self.buttons = Buttons()
        self.eyes = None  # set by the walk script to an Eyes object

        page = PAGE_PATH.read_bytes()
        controller = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass  # keep the walk's terminal output readable

            def _send(self, code, body=b"", content_type="application/json"):
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path in ("/", "/index.html"):
                    self._send(200, page, "text/html; charset=utf-8")
                else:
                    self._send(404, b"{}")

            def do_POST(self):
                try:
                    length = min(int(self.headers.get("Content-Length", 0)), 4096)
                    data = json.loads(self.rfile.read(length) or b"{}")
                    if not isinstance(data, dict):
                        raise ValueError("body must be a JSON object")

                    if self.path == "/state":
                        controller._set_state(data)
                    elif self.path == "/press":
                        controller._press(data.get("name"))
                    elif self.path == "/eye":
                        controller._toggle_eye(data.get("side"))
                    else:
                        self._send(404, b"{}")
                        return
                except (ValueError, TypeError):
                    self._send(400, b'{"error": "bad request"}')
                    return
                self._send(200, json.dumps(controller._status()).encode())

        self.server = ThreadingHTTPServer((host, port), Handler)
        self.server.daemon_threads = True
        Thread(target=self.server.serve_forever, daemon=True).start()

        print(f"Web controller: open http://{_local_ip()}:{port} on your phone")

    def _set_state(self, data):
        def num(key, low, high):
            value = float(data.get(key, 0.0))
            if value != value:  # NaN
                raise ValueError(f"{key} is NaN")
            return max(low, min(high, value))

        # parse everything first, so a bad field doesn't leave a half-updated state
        move_x = num("move_x", -1.0, 1.0)
        move_y = num("move_y", -1.0, 1.0)
        turn = num("turn", -1.0, 1.0)
        left_trigger = num("lt", 0.0, 1.0)
        right_trigger = num("rt", 0.0, 1.0)
        sprint = bool(data.get("sprint", False))
        head_mode = bool(data.get("head_mode", False))
        head_pitch = num("head_pitch", -1.0, 1.0)
        head_yaw = num("head_yaw", -1.0, 1.0)
        head_roll = num("head_roll", -1.0, 1.0)

        with self.lock:
            self.move_x, self.move_y, self.turn = move_x, move_y, turn
            self.head_mode = head_mode
            self.head_pitch, self.head_yaw, self.head_roll = head_pitch, head_yaw, head_roll
            self.left_trigger, self.right_trigger = left_trigger, right_trigger
            self.sprint = sprint
            self.last_state_time = time.time()

    def _press(self, name):
        if name in VALID_PRESSES:
            with self.lock:
                self.pending.add(name)

    def _toggle_eye(self, side):
        if side not in ("left", "right"):
            raise ValueError("side must be left or right")
        if self.eyes is not None:
            self.eyes.set_eye(side, not self.eyes.state()[side])

    def _status(self):
        eyes = self.eyes.state() if self.eyes is not None else None
        return {
            "ok": True,
            "paused": self.paused_hint,
            "eyes": eyes,
            "freq_offset": self.freq_offset_hint,
            # Speed limits the -1..1 stick values are scaled to, so the page can show real units
            "ranges": {
                "x": X_RANGE,
                "y": Y_RANGE,
                "yaw": YAW_RANGE,
                # in the page's convention (up/left = +), so it can show real angles
                "head_pitch": _page_range(HEAD_PITCH_RANGE, HEAD_PITCH_SIGN),
                "head_yaw": _page_range(HEAD_YAW_RANGE, HEAD_YAW_SIGN),
                "head_roll": _page_range(HEAD_ROLL_RANGE, HEAD_ROLL_SIGN),
            },
        }

    def set_paused(self, paused):
        """Optional: lets the page show whether the walk is paused."""
        self.paused_hint = paused

    @property
    def head_control_mode(self):
        """Same name as XBoxController's: the walk script stands still while it
        is True. It stays True if the page goes quiet, so a lost connection in
        head mode leaves the robot standing, not stepping."""
        with self.lock:
            return self.head_mode

    def set_freq_offset(self, offset):
        """Optional: lets the page show the phase frequency factor offset."""
        self.freq_offset_hint = round(float(offset), 3)

    def get_last_command(self):
        with self.lock:
            alive = time.time() - self.last_state_time < WATCHDOG_S
            head = np.zeros(3)
            if alive:
                move_x, move_y, turn = self.move_x, self.move_y, self.turn
                sprint = self.sprint
                if self.head_mode:
                    # Walking and head control never mix, as with the Xbox controller
                    move_x = move_y = turn = 0.0
                    sprint = False
                    head = np.array(
                        [
                            _scale(HEAD_PITCH_SIGN * self.head_pitch, HEAD_PITCH_RANGE),
                            _scale(HEAD_YAW_SIGN * self.head_yaw, HEAD_YAW_RANGE),
                            _scale(HEAD_ROLL_SIGN * self.head_roll, HEAD_ROLL_RANGE),
                        ]
                    )
            else:
                # No page: stop walking and bring the head back to the centre
                move_x = move_y = turn = 0.0
                sprint = False
            pending = self.pending
            self.pending = set()
            left_trigger = self.left_trigger
            right_trigger = self.right_trigger

            now = time.monotonic()
            dt = 0.0 if self.head_out_time is None else now - self.head_out_time
            self.head_out_time = now
            step = HEAD_RATE_RAD_S * min(dt, 0.2)
            self.head_out = self.head_out + np.clip(head - self.head_out, -step, step)
            head_out = self.head_out.copy()

        last_commands = np.around(
            [
                _scale(move_x, X_RANGE),
                _scale(move_y, Y_RANGE),
                _scale(turn, YAW_RANGE),
                0.0,  # neck pitch stays at 0, as with the Xbox controller
                head_out[0],  # head pitch
                head_out[1],  # head yaw
                head_out[2],  # head roll
            ],
            3,
        )

        # A press is a short pulse: pressed on this call, released on the next one
        self.buttons.update(
            "A" in pending,
            "B" in pending,
            "X" in pending,
            False,  # Y: head mode is a field of /state, not a button press
            sprint,
            False,
            "dpad_up" in pending,
            "dpad_down" in pending,
        )

        return last_commands, self.buttons, left_trigger, right_trigger


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Test the web controller without the robot")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    controller = WebController(20, port=args.port)
    last = None
    try:
        while True:
            cmds, buttons, lt, rt = controller.get_last_command()
            current = (tuple(cmds[:3]), buttons.LB.is_pressed, lt, rt)
            if current != last:
                print(f"cmd={list(cmds[:3])} sprint={buttons.LB.is_pressed} lt={lt} rt={rt}")
                last = current
            for name in ("A", "B", "X", "dpad_up", "dpad_down"):
                if getattr(buttons, name).triggered:
                    print(f"{name} triggered")
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
