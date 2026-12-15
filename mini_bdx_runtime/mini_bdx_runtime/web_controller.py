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
        self.speech = None  # set by the walk script to a Speech object
        self.voice = None  # set by the walk script to a VoiceChat object
        self.battery = None  # set by the walk script to a Battery object
        # Moves asked for by the voice chat: (move_x, move_y, turn) until a time.
        # Only used while the page's sticks are at rest; touching them cancels it.
        self.agent_move_cmd = (0.0, 0.0, 0.0)
        self.agent_move_until = 0.0
        # A move counted in steps: steps still to go (None: a timed move). The
        # walk loop calls agent_step() at each step; agent_move_until is then
        # only a safety limit.
        self.agent_steps_left = None
        self.agent_wiggle_until = 0.0
        # Head poses asked for by the voice chat: [(end time, (pitch, yaw, roll))],
        # in the page's -1..1 convention. While it runs and until the head is back
        # at the centre, the robot stands still as in head mode.
        self.agent_head_plan = []
        self.agent_head_settling = False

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
                elif self.path == "/voices":
                    self._send(200, json.dumps(controller._voices()).encode())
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
                    elif self.path == "/say":
                        controller._say(data.get("text"), data.get("mode") == "ask")
                    elif self.path == "/listen":
                        controller._listen(bool(data.get("on")))
                    elif self.path == "/voice":
                        controller._set_voice(data.get("voice"))
                    elif self.path == "/interrupt":
                        if controller.voice is not None:
                            controller.voice.interrupt()
                    elif self.path == "/wake":
                        if controller.voice is not None:
                            controller.voice.set_wake(bool(data.get("on")))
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

    def _say(self, text, ask=False):
        """ask: the text goes to the chat, which answers and may act;
        otherwise the robot just reads it out."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        if ask and self.voice is not None:
            self.agent_stop()  # a new request replaces what it was told before
            self.voice.ask_text(text)
        elif self.speech is not None:
            self.speech.say(text[:500])

    def _voices(self):
        """The server's voices and the one in use, for the page's voice menu."""
        if self.speech is None:
            return {"voices": [], "voice": None}
        health = self.speech.health() or {}
        return {
            "voices": health.get("voices", []),
            "labels": health.get("voice_labels", {}),
            "voice": self.speech.voice or health.get("voice"),
        }

    def _set_voice(self, voice):
        if self.speech is None or not isinstance(voice, str) or not voice:
            raise ValueError("no speech, or no voice given")
        try:
            self.speech.set_voice(voice)
        except OSError as e:
            raise ValueError(f"voice server: {e}")
        self.speech.say("Xin chào, đây là giọng mới của Vịt!")

    def _listen(self, on):
        if self.voice is None:
            return
        if on:
            self.agent_stop()  # talking to the robot stops what it was told before
            self.voice.start()
        else:
            self.voice.stop()

    # Voice chat actions. Safe to call from any thread.
    AGENT_MOVES = {
        "forward": (0.8, 0.0, 0.0),
        "backward": (-0.8, 0.0, 0.0),
        "left": (0.0, 0.8, 0.0),
        "right": (0.0, -0.8, 0.0),
        "turn_left": (0.0, 0.0, 0.6),
        "turn_right": (0.0, 0.0, -0.6),
    }
    AGENT_MAX_S = 5.0
    AGENT_MAX_STEPS = 20  # about 4.3 steps a second at voice chat speed
    AGENT_GESTURE_MAX_S = 30.0  # nodding, shaking, tilting, antennas: asked for "10 giây"

    # Head poses, page convention: pitch up +, yaw left +, roll tilt left +
    AGENT_LOOKS = {
        "up": (0.6, 0.0, 0.0),
        "down": (-0.9, 0.0, 0.0),
        "left": (0.0, 0.8, 0.0),
        "right": (0.0, -0.8, 0.0),
        "tilt_left": (0.0, 0.0, 0.8),
        "tilt_right": (0.0, 0.0, -0.8),
        "center": (0.0, 0.0, 0.0),
    }
    # Gestures: (pose, seconds) steps. The head moves at HEAD_RATE_RAD_S, so each
    # step is long enough to get there.
    AGENT_GESTURES = {
        "nod": [((-0.9, 0.0, 0.0), 0.4), ((0.3, 0.0, 0.0), 0.4)] * 3,
        "shake": [((0.0, 0.6, 0.0), 0.45), ((0.0, -0.6, 0.0), 0.45)] * 3,
        "tilt": [((0.0, 0.0, 0.8), 1.5)],
    }

    def agent_move(self, direction, seconds=2.0, steps=None):
        """Walks for some seconds, or for some steps when steps is given.
        Returns the seconds it takes (for steps, the most it can take)."""
        cmd = self.AGENT_MOVES.get(direction)
        if cmd is None:
            raise ValueError(f"unknown direction {direction!r}")
        if steps is not None:
            steps = max(1, min(self.AGENT_MAX_STEPS, int(round(float(steps)))))
            # a safety limit, in case steps are not counted (walk loop stalled)
            seconds = 1.5 + 0.35 * steps
        else:
            seconds = max(0.5, min(self.AGENT_MAX_S, float(seconds)))
        with self.lock:
            self.agent_head_plan = []  # walking needs the head centred
            self.agent_move_cmd = cmd
            self.agent_move_until = time.time() + seconds
            self.agent_steps_left = steps
        return seconds

    def agent_step(self):
        """Called by the walk loop each time a foot lands (half a gait period)."""
        with self.lock:
            if self.agent_steps_left is None or time.time() >= self.agent_move_until:
                return
            self.agent_steps_left -= 1
            if self.agent_steps_left <= 0:
                self.agent_steps_left = None
                self.agent_move_until = 0.0

    def agent_moving(self):
        with self.lock:
            return time.time() < self.agent_move_until

    def agent_stop(self):
        with self.lock:
            self.agent_move_until = 0.0
            self.agent_steps_left = None
            self.agent_head_plan = []
            self.agent_wiggle_until = 0.0

    def _agent_head(self, steps):
        """Returns how long it takes, with the head's way back to the centre."""
        now = time.time()
        plan = []
        for pose, seconds in steps:
            now += seconds
            plan.append((now, pose))
        with self.lock:
            self.agent_move_until = 0.0  # the robot stands still for head moves
            self.agent_head_plan = plan
            self.agent_head_settling = True
        return sum(seconds for _, seconds in steps) + 0.6

    def agent_look(self, direction, seconds=2.0):
        pose = self.AGENT_LOOKS.get(direction)
        if pose is None:
            raise ValueError(f"unknown look direction {direction!r}")
        return self._agent_head([(pose, max(0.5, min(self.AGENT_MAX_S, float(seconds))))])

    def agent_gesture(self, name, seconds=None):
        """seconds None: the usual gesture; else repeat it (tilt: hold it) that long."""
        steps = self.AGENT_GESTURES.get(name)
        if steps is None:
            raise ValueError(f"unknown gesture {name!r}")
        if seconds:
            seconds = max(1.0, min(self.AGENT_GESTURE_MAX_S, float(seconds)))
            if len(steps) == 1:
                steps = [(steps[0][0], seconds)]
            else:
                cycle = steps[:2]
                n = max(1, round(seconds / sum(s for _, s in cycle)))
                steps = cycle * n
        return self._agent_head(steps)

    def _agent_head_pose(self, now):
        """The voice chat's head pose now, or None. Called with the lock held."""
        while self.agent_head_plan and self.agent_head_plan[0][0] <= now:
            self.agent_head_plan.pop(0)
        return self.agent_head_plan[0][1] if self.agent_head_plan else None

    # Dance: one bar of four beats, 0.5 s each (120 bpm), pose = (pitch, yaw, roll).
    # Sway and tilt left, bob, sway and tilt right, bob; every other bar, nods.
    DANCE_BARS = [
        [((0.1, 0.3, 0.5), 0.5), ((-0.4, 0.0, 0.0), 0.5),
         ((0.1, -0.3, -0.5), 0.5), ((-0.4, 0.0, 0.0), 0.5)],
        [((0.3, 0.0, 0.0), 0.5), ((-0.5, 0.0, 0.0), 0.5),
         ((0.3, 0.0, 0.0), 0.5), ((-0.5, 0.0, 0.0), 0.5)],
    ]

    def agent_dance(self, seconds=8.0):
        """Head sways and bobs while the antennas flap; the robot stands still."""
        seconds = max(2.0, min(self.AGENT_GESTURE_MAX_S, float(seconds or 8.0)))
        steps = []
        while sum(s for _, s in steps) < seconds - 0.25:
            steps += self.DANCE_BARS[len(steps) // 4 % len(self.DANCE_BARS)]
        took = self._agent_head(steps)
        with self.lock:
            self.agent_wiggle_until = time.time() + sum(s for _, s in steps)
        return took

    def agent_wiggle(self, seconds=3.0):
        seconds = max(0.5, min(self.AGENT_GESTURE_MAX_S, float(seconds or 3.0)))
        with self.lock:
            self.agent_wiggle_until = time.time() + seconds
        return seconds

    def _status(self):
        eyes = self.eyes.state() if self.eyes is not None else None
        return {
            "ok": True,
            "paused": self.paused_hint,
            "eyes": eyes,
            "freq_offset": self.freq_offset_hint,
            "speech": self.speech is not None or self.voice is not None,
            "speaking": bool((self.speech is not None and self.speech.speaking)
                             or getattr(self.voice, "speaking", False)),
            # False when the voice server (or Qwen, with --voice_chat qwen) can't
            # be reached: the page greys out the talk buttons
            "voice_server": (self.voice.online if hasattr(self.voice, "online")
                             else self.speech.online if self.speech is not None else None),
            "speech_error": self.speech.recent_error() if self.speech is not None else "",
            "voice": self.voice.status() if self.voice is not None else None,
            "battery": self.battery.status() if self.battery is not None else None,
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
        head mode leaves the robot standing, not stepping. Also True while a
        voice chat head move runs and its head returns to the centre."""
        with self.lock:
            return self.head_mode or self.agent_head_settling

    def set_freq_offset(self, offset):
        """Optional: lets the page show the phase frequency factor offset."""
        self.freq_offset_hint = round(float(offset), 3)

    def get_last_command(self):
        with self.lock:
            now_wall = time.time()
            alive = now_wall - self.last_state_time < WATCHDOG_S
            head = np.zeros(3)
            if alive:
                move_x, move_y, turn = self.move_x, self.move_y, self.turn
                sprint = self.sprint
                if move_x or move_y or turn or self.head_mode:
                    self.agent_move_until = 0.0  # the person driving wins
                    self.agent_head_plan = []
                elif now_wall < self.agent_move_until:
                    move_x, move_y, turn = self.agent_move_cmd
                agent_pose = self._agent_head_pose(now_wall)
                if agent_pose is not None:
                    move_x = move_y = turn = 0.0
                    sprint = False
                    head = np.array(
                        [
                            _scale(HEAD_PITCH_SIGN * agent_pose[0], HEAD_PITCH_RANGE),
                            _scale(HEAD_YAW_SIGN * agent_pose[1], HEAD_YAW_RANGE),
                            _scale(HEAD_ROLL_SIGN * agent_pose[2], HEAD_ROLL_RANGE),
                        ]
                    )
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
                self.agent_move_until = 0.0
                self.agent_head_plan = []
            pending = self.pending
            self.pending = set()
            left_trigger = self.left_trigger
            right_trigger = self.right_trigger
            if now_wall < self.agent_wiggle_until:
                # Antennas flap 4 times a second; a square wave keeps the slow PWM writes few
                up = int(now_wall * 4) % 2 == 0
                left_trigger, right_trigger = (0.8, 0.0) if up else (0.0, 0.8)

            now = time.monotonic()
            dt = 0.0 if self.head_out_time is None else now - self.head_out_time
            self.head_out_time = now
            step = HEAD_RATE_RAD_S * min(dt, 0.2)
            self.head_out = self.head_out + np.clip(head - self.head_out, -step, step)
            head_out = self.head_out.copy()
            # After a voice chat head move, keep standing until the head is back
            if self.agent_head_settling and not self.agent_head_plan:
                if np.abs(head_out).max() < 0.01:
                    self.agent_head_settling = False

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
