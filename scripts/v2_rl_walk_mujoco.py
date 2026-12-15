import threading
import time
import pickle

import numpy as np
from mini_bdx_runtime.rustypot_position_hwi import HWI
from mini_bdx_runtime.onnx_infer import OnnxInfer

from mini_bdx_runtime.raw_imu import Imu
from mini_bdx_runtime.poly_reference_motion import PolyReferenceMotion
from mini_bdx_runtime.feet_contacts import FeetContacts
from mini_bdx_runtime.eyes import Eyes
from mini_bdx_runtime.sounds import Sounds
from mini_bdx_runtime.antennas import Antennas
from mini_bdx_runtime.speech import Speech
from mini_bdx_runtime.battery import Battery
from mini_bdx_runtime.serial_port import find_motor_port
from mini_bdx_runtime.voice_chat import VoiceChat
from mini_bdx_runtime.projector import Projector
from mini_bdx_runtime.rl_utils import make_action_dict, LowPassActionFilter
from mini_bdx_runtime.duck_config import DuckConfig

import os

HOME_DIR = os.path.expanduser("~")


class RLWalk:
    def __init__(
        self,
        onnx_model_path: str,
        duck_config_path: str = f"{HOME_DIR}/duck_config.json",
        serial_port: str = None,
        control_freq: float = 50,
        pid=[30, 0, 0],
        action_scale=0.25,
        commands=False,
        controller="xbox",
        web_port=8080,
        pitch_bias=0,
        save_obs=False,
        replay_obs=None,
        cutoff_frequency=None,
        voice_chat="server",
    ):

        self.duck_config = DuckConfig(config_json_path=duck_config_path)

        self.commands = commands
        self.pitch_bias = pitch_bias

        self.onnx_model_path = onnx_model_path
        self.policy = OnnxInfer(self.onnx_model_path, awd=True)

        self.num_dofs = 14
        self.max_motor_velocity = 5.24  # rad/s

        # Control
        self.control_freq = control_freq
        self.pid = pid

        self.save_obs = save_obs
        if self.save_obs:
            self.saved_obs = []

        self.replay_obs = replay_obs
        if self.replay_obs is not None:
            self.replay_obs = pickle.load(open(self.replay_obs, "rb"))

        self.action_filter = None
        if cutoff_frequency is not None:
            self.action_filter = LowPassActionFilter(
                self.control_freq, cutoff_frequency
            )

        # Battery level, read from the servos while the robot stands still.
        # Opened before HWI: rustypot locks the port for itself once it has it.
        port = serial_port or find_motor_port()
        self.battery = None
        try:
            self.battery = Battery(port, [12, 22, 31], on_low=self.battery_low)  # hips, head
        except Exception as e:
            print("Battery monitor unavailable:", e)
        self.hwi = HWI(self.duck_config, port)

        self.start()

        self.imu = Imu(
            sampling_freq=int(self.control_freq),
            user_pitch_bias=self.pitch_bias,
            upside_down=self.duck_config.imu_upside_down,
            yaw_offset_deg=self.duck_config.imu_yaw_offset_deg,
        )

        self.feet_contacts = FeetContacts()

        # Scales
        self.action_scale = action_scale

        self.last_action = np.zeros(self.num_dofs)
        self.last_last_action = np.zeros(self.num_dofs)
        self.last_last_last_action = np.zeros(self.num_dofs)

        self.init_pos = list(self.hwi.init_pos.values())

        self.motor_targets = np.array(self.init_pos.copy())
        self.prev_motor_targets = np.array(self.init_pos.copy())

        self.last_commands = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

        self.paused = self.duck_config.start_paused

        self.command_freq = 20  # hz
        if self.commands:
            if controller == "keyboard":
                from mini_bdx_runtime.keyboard_controller import KeyboardController

                self.xbox_controller = KeyboardController(self.command_freq)
            elif controller == "web":
                from mini_bdx_runtime.web_controller import WebController

                self.xbox_controller = WebController(self.command_freq, port=web_port)
                self.xbox_controller.set_paused(self.paused)
                self.xbox_controller.set_freq_offset(
                    self.duck_config.phase_frequency_factor_offset
                )
            else:
                from mini_bdx_runtime.xbox_controller import XBoxController

                self.xbox_controller = XBoxController(self.command_freq)

        # Reference motion, but we only really need the length of one phase
        # TODO
        self.PRM = PolyReferenceMotion("./polynomial_coefficients.pkl")
        self.imitation_i = 0
        self.imitation_phase = np.array([0, 0])
        self.gait_half = 0  # which half of the gait period: a change is a step
        self.phase_frequency_factor = 1.0
        self.phase_frequency_factor_offset = (
            self.duck_config.phase_frequency_factor_offset
        )

        self.last_antenna_target = None  # last (left, right) antenna command written

        # Head mode (web "Đầu" button, Xbox Y): the robot stands still and only
        # the head moves. Set to (start leg targets, start time) while active.
        self.head_hold = None

        # Optional expression features
        self.eyes = None
        if self.duck_config.eyes:
            self.eyes = Eyes()
        elif controller == "web" and self.commands:
            # Eyes off, no blinking: the web page buttons switch them by hand
            self.eyes = Eyes(blink=False)
        if self.eyes is not None and controller == "web" and self.commands:
            self.xbox_controller.eyes = self.eyes
        if self.duck_config.projector:
            self.projector = Projector()
        if self.duck_config.speaker:
            self.sounds = Sounds(
                volume=1.0, sound_directory="../mini_bdx_runtime/assets/"
            )
        if self.duck_config.antennas:
            self.antennas = Antennas()
        self.speech = None
        self.voice = None
        if self.duck_config.voice_server_url:
            url = self.duck_config.voice_server_url
            self.speech = Speech(url, self.duck_config.tts_voice)
            self.speech.restore_voice()  # the voice picked on the page, if any
            if self.speech.health() is None:
                print(
                    f"Warning: voice server {url} is not answering; "
                    "the robot will not speak until it does"
                )
            if controller == "web" and self.commands:
                self.xbox_controller.speech = self.speech
                if voice_chat == "server":
                    # Push-to-talk from the web page
                    self.voice = VoiceChat(url, self.speech, on_action=self.voice_action)
                    self.xbox_controller.voice = self.voice
        if voice_chat == "qwen" and controller == "web" and self.commands:
            # The mic goes straight to Qwen-Omni-Realtime, which answers out
            # loud and calls the robot's actions: no voice server needed
            from mini_bdx_runtime.qwen_realtime import RealtimeVoice

            self.voice = RealtimeVoice(
                on_action=self.voice_action,
                battery_status=lambda: self.battery.status() if self.battery is not None else None,
                voice=self.duck_config.qwen_voice or "Tina",
            )
            self.xbox_controller.voice = self.voice
        if controller == "web" and self.commands:
            self.xbox_controller.battery = self.battery

    def battery_low(self, voltage):
        print(f"Battery low: {voltage:.1f} V")
        if self.speech is not None:
            self.speech.say("Vịt đang đói, hãy cho Vịt ăn!")

    def voice_action(self, name, args):
        """Runs a robot action the voice chat asked for (from its worker thread).
        Returns how many seconds it takes."""
        print("Voice action:", name, args)
        controller = self.xbox_controller
        if name == "battery":
            status = self.battery.status() if self.battery is not None else None
            if status is None:
                text = "Vịt chưa đo được pin, để Vịt đứng yên một chút rồi hỏi lại nhé."
            else:
                volts = f"{status['voltage']:.1f}".replace(".", ",")
                text = f"Pin của Vịt còn khoảng {status['percent']} phần trăm, {volts} vôn."
                if status["hungry"]:
                    text += " Vịt đang đói, hãy cho Vịt ăn!"
                elif status["percent"] < 30:
                    text += " Sắp đói rồi đó."
            if self.speech is not None:
                self.speech.say(text)
            return 4.0
        if name == "move":
            if self.battery is not None and self.battery.hungry:
                if self.speech is not None:
                    self.speech.say("Vịt đói quá, không đi nổi. Hãy cho Vịt ăn!")
                return 0.0
            steps = args.get("steps")
            if not steps:
                return controller.agent_move(args.get("direction"), args.get("seconds", 2))
            # counted in steps: wait here (worker thread) until the last step,
            # so the next action starts right after it
            limit = time.time() + controller.agent_move(args.get("direction"), steps=steps)
            while controller.agent_moving() and time.time() < limit:
                time.sleep(0.05)
            return 0.0
        if name == "stop":
            controller.agent_stop()
        elif name == "play_sound" and self.duck_config.speaker:
            self.sounds.play(f"{args.get('name')}.wav")
            return 1.0
        elif name == "toggle_light" and self.duck_config.projector:
            self.projector.switch()
        elif name == "dance":
            return controller.agent_dance(args.get("seconds") or 8.0)
        elif name == "wiggle_antennas":
            return controller.agent_wiggle(args.get("seconds") or 3.0)
        elif name == "look":
            return controller.agent_look(args.get("direction"), args.get("seconds", 2))
        elif name == "head_gesture":
            return controller.agent_gesture(args.get("gesture"), args.get("seconds"))
        elif name == "eyes" and self.eyes is not None:
            mode = args.get("mode")
            if mode not in ("on", "off", "blink", "wink_left", "wink_right"):
                raise ValueError(f"unknown eyes mode {mode!r}")
            # blinks take a second: run them aside, the head can move meanwhile
            threading.Thread(target=self.eyes_action, args=(mode,), daemon=True).start()
            return {"blink": 1.2, "wink_left": 0.6, "wink_right": 0.6}.get(mode, 0.0)
        return 0.0

    def eyes_action(self, mode):
        """Eye effects for the voice chat (runs in its worker thread)."""
        eyes = self.eyes
        if mode in ("on", "off"):
            eyes.set_eye("left", mode == "on")
            eyes.set_eye("right", mode == "on")
        elif mode == "blink":
            for _ in range(3):
                eyes.set_eye("left", False)
                eyes.set_eye("right", False)
                time.sleep(0.15)
                eyes.set_eye("left", True)
                eyes.set_eye("right", True)
                time.sleep(0.25)
        elif mode in ("wink_left", "wink_right"):
            side = "left" if mode == "wink_left" else "right"
            other = "right" if side == "left" else "left"
            eyes.set_eye(other, True)
            eyes.set_eye(side, False)
            time.sleep(0.5)
            eyes.set_eye(side, True)
        else:
            raise ValueError(f"unknown eyes mode {mode!r}")

    def get_obs(self):

        imu_data = self.imu.get_data()

        dof_pos = self.hwi.get_present_positions(
            ignore=[
                "left_antenna",
                "right_antenna",
            ]
        )  # rad

        dof_vel = self.hwi.get_present_velocities(
            ignore=[
                "left_antenna",
                "right_antenna",
            ]
        )  # rad/s

        if dof_pos is None or dof_vel is None:
            return None

        if len(dof_pos) != self.num_dofs:
            print(f"ERROR len(dof_pos) != {self.num_dofs}")
            return None

        if len(dof_vel) != self.num_dofs:
            print(f"ERROR len(dof_vel) != {self.num_dofs}")
            return None

        cmds = self.last_commands

        feet_contacts = self.feet_contacts.get()

        obs = np.concatenate(
            [
                imu_data["gyro"],
                imu_data["accelero"],
                cmds,
                dof_pos - self.init_pos,
                dof_vel * 0.05,
                self.last_action,
                self.last_last_action,
                self.last_last_last_action,
                self.motor_targets,
                feet_contacts,
                self.imitation_phase,
            ]
        )

        return obs

    def start(self):
        kps = [self.pid[0]] * 14
        kds = [self.pid[2]] * 14

        # lower head kps
        kps[5:9] = [8, 8, 8, 8]

        self.hwi.set_kps(kps)
        self.hwi.set_kds(kds)
        self.hwi.turn_on()

        time.sleep(2)

    def get_phase_frequency_factor(self, x_velocity):

        max_phase_frequency = 1.2
        min_phase_frequency = 1.0

        # Perform linear interpolation
        freq = min_phase_frequency + (abs(x_velocity) / 0.15) * (
            max_phase_frequency - min_phase_frequency
        )

        return freq

    HEAD_HOLD_BLEND_S = 0.6  # time to bring the legs to the standing pose

    def hold_head_pose(self, t):
        """One control step of head mode: legs ease into the standing pose and
        stay there, the head follows the controller's offsets. Returns False if
        the motors stopped answering."""
        if self.head_hold is None:
            print("HEAD MODE: standing still")
            self.head_hold = (np.array(self.motor_targets, dtype=float), t)
        start_targets, t0 = self.head_hold
        alpha = min(1.0, (t - t0) / self.HEAD_HOLD_BLEND_S)
        targets = (1 - alpha) * start_targets + alpha * np.array(self.init_pos)
        targets[5:9] = np.array(self.init_pos)[5:9] + np.array(self.last_commands[3:])
        self.motor_targets = targets
        try:
            self.hwi.set_position_all(
                make_action_dict(targets, list(self.hwi.joints.keys()))
            )
        except OSError as e:
            print("Motor write failed:", e)
            return False
        time.sleep(max(0, 1 / self.control_freq - (time.time() - t)))
        return True

    def leave_head_mode(self):
        """Restart the policy as at start-up: standing pose, empty history."""
        print("HEAD MODE: walking again")
        self.head_hold = None
        self.motor_targets = np.array(self.init_pos.copy())
        self.prev_motor_targets = np.array(self.init_pos.copy())
        self.last_action = np.zeros(self.num_dofs)
        self.last_last_action = np.zeros(self.num_dofs)
        self.last_last_last_action = np.zeros(self.num_dofs)
        self.imitation_i = 0
        if self.action_filter is not None:
            self.action_filter.last_action = np.array(self.init_pos.copy())

    def run(self):
        i = 0
        comm_failures = 0
        MAX_COMM_FAILURES = int(self.control_freq)  # ~1 s of failed reads
        try:
            print("Starting")
            start_t = time.time()
            while True:
                left_trigger = 0
                right_trigger = 0
                t = time.time()

                if self.commands:
                    self.last_commands, self.buttons, left_trigger, right_trigger = (
                        self.xbox_controller.get_last_command()
                    )
                    if self.buttons.dpad_up.triggered:
                        self.phase_frequency_factor_offset += 0.05
                        if hasattr(self.xbox_controller, "set_freq_offset"):
                            self.xbox_controller.set_freq_offset(
                                self.phase_frequency_factor_offset
                            )
                        print(
                            f"Phase frequency factor offset {round(self.phase_frequency_factor_offset, 3)}"
                        )

                    if self.buttons.dpad_down.triggered:
                        self.phase_frequency_factor_offset -= 0.05
                        if hasattr(self.xbox_controller, "set_freq_offset"):
                            self.xbox_controller.set_freq_offset(
                                self.phase_frequency_factor_offset
                            )
                        print(
                            f"Phase frequency factor offset {round(self.phase_frequency_factor_offset, 3)}"
                        )

                    if self.buttons.LB.is_pressed:
                        self.phase_frequency_factor = 1.3
                    else:
                        self.phase_frequency_factor = 1.0

                    if self.buttons.X.triggered:
                        if self.duck_config.projector:
                            self.projector.switch()

                    if self.buttons.B.triggered:
                        if self.duck_config.speaker:
                            self.sounds.play_random_sound()

                    if self.duck_config.antennas:
                        # Each PWM write is slow (sysfs): only write when a
                        # trigger moved, so the control loop keeps its budget.
                        antenna_target = (right_trigger, left_trigger)
                        if antenna_target != self.last_antenna_target:
                            self.antennas.set_position_left(right_trigger)
                            self.antennas.set_position_right(left_trigger)
                            self.last_antenna_target = antenna_target

                    if self.buttons.A.triggered:
                        self.paused = not self.paused
                        if self.paused:
                            print("PAUSE")
                        else:
                            print("UNPAUSE")
                        if hasattr(self.xbox_controller, "set_paused"):
                            self.xbox_controller.set_paused(self.paused)

                if self.battery is not None:
                    if self.battery.hungry:
                        # Low battery: no walking or turning, only standing
                        self.last_commands = np.array(self.last_commands, dtype=float)
                        self.last_commands[:3] = 0.0
                    # Between two motor reads of this loop: never mixes with them
                    moving = any(abs(c) > 0.01 for c in self.last_commands[:3])
                    self.battery.update(moving and not self.paused)

                if self.paused:
                    time.sleep(0.1)
                    continue

                if self.commands and getattr(
                    self.xbox_controller, "head_control_mode", False
                ):
                    # Stepping in place with the head off-centre makes the body
                    # turn, so in head mode the policy stops and the legs hold
                    # the standing pose.
                    if not self.hold_head_pose(t):
                        break
                    continue
                if self.head_hold is not None:
                    self.leave_head_mode()

                obs = self.get_obs()
                if obs is None:
                    # Motor reads failed. A few in a row happen; a long run
                    # means the board is gone (USB reset, power loss): stop
                    # instead of spinning on I/O errors forever.
                    comm_failures += 1
                    if comm_failures >= MAX_COMM_FAILURES:
                        print(
                            f"Lost communication with the motors "
                            f"({comm_failures} failed reads in a row), stopping"
                        )
                        try:
                            self.hwi.turn_off()
                        except Exception as e:
                            print("Could not disable torque:", e)
                        break
                    time.sleep(1 / self.control_freq)
                    continue
                comm_failures = 0

                self.imitation_i += 1 * (
                    self.phase_frequency_factor + self.phase_frequency_factor_offset
                )
                self.imitation_i = self.imitation_i % self.PRM.nb_steps_in_period
                # one step each half gait period: count them for "đi 3 bước"
                half = int(self.imitation_i / (self.PRM.nb_steps_in_period / 2))
                if half != self.gait_half:
                    self.gait_half = half
                    if hasattr(self.xbox_controller, "agent_step"):
                        self.xbox_controller.agent_step()
                self.imitation_phase = np.array(
                    [
                        np.cos(
                            self.imitation_i / self.PRM.nb_steps_in_period * 2 * np.pi
                        ),
                        np.sin(
                            self.imitation_i / self.PRM.nb_steps_in_period * 2 * np.pi
                        ),
                    ]
                )

                if self.save_obs:
                    self.saved_obs.append(obs)

                if self.replay_obs is not None:
                    if i < len(self.replay_obs):
                        obs = self.replay_obs[i]
                    else:
                        print("BREAKING ")
                        break

                action = self.policy.infer(obs)

                self.last_last_last_action = self.last_last_action.copy()
                self.last_last_action = self.last_action.copy()
                self.last_action = action.copy()

                # action = np.zeros(10)

                self.motor_targets = self.init_pos + action * self.action_scale

                # self.motor_targets = np.clip(
                #     self.motor_targets,
                #     self.prev_motor_targets
                #     - self.max_motor_velocity * (1 / self.control_freq),  # control dt
                #     self.prev_motor_targets
                #     + self.max_motor_velocity * (1 / self.control_freq),  # control dt
                # )

                if self.action_filter is not None:
                    self.action_filter.push(self.motor_targets)
                    filtered_motor_targets = self.action_filter.get_filtered_action()
                    if (
                        time.time() - start_t > 1
                    ):  # give time to the filter to stabilize
                        self.motor_targets = filtered_motor_targets

                self.prev_motor_targets = self.motor_targets.copy()

                head_motor_targets = self.last_commands[3:] + self.motor_targets[5:9]
                self.motor_targets[5:9] = head_motor_targets

                action_dict = make_action_dict(
                    self.motor_targets, list(self.hwi.joints.keys())
                )

                try:
                    self.hwi.set_position_all(action_dict)
                except OSError as e:
                    print("Motor write failed:", e)
                    comm_failures += 1
                    if comm_failures >= MAX_COMM_FAILURES:
                        print("Lost communication with the motors, stopping")
                        break

                i += 1

                took = time.time() - t
                # print("Full loop took", took, "fps : ", np.around(1 / took, 2))
                if (1 / self.control_freq - took) < 0:
                    print(
                        "Policy control budget exceeded by",
                        np.around(took - 1 / self.control_freq, 3),
                    )
                time.sleep(max(0, 1 / self.control_freq - took))

        except KeyboardInterrupt:
            # A failure while switching off one extra (e.g. a PWM write cut by
            # Ctrl+C) must not skip the others or the saving of the obs.
            stops = [self.feet_contacts.stop]
            if self.battery is not None:
                stops.append(self.battery.close)
            if self.voice is not None:
                stops.append(self.voice.close)
            if self.duck_config.antennas:
                stops.append(self.antennas.stop)
            if self.eyes is not None:
                stops.append(self.eyes.stop)
            if self.duck_config.projector:
                stops.append(self.projector.stop)
            for stop in stops:
                try:
                    stop()
                # BaseException: the PWM library re-raises the stored
                # KeyboardInterrupt that cut its last write.
                except BaseException as e:
                    print(f"Error while stopping {stop.__qualname__}: {e!r}")

        if self.save_obs:
            pickle.dump(self.saved_obs, open("robot_saved_obs.pkl", "wb"))
        print("TURNING OFF")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx_model_path", type=str, required=True)
    parser.add_argument(
        "--duck_config_path",
        type=str,
        required=False,
        default=f"{HOME_DIR}/duck_config.json",
    )
    parser.add_argument(
        "--serial_port",
        type=str,
        default=None,
        help="motor board serial port (default: auto-detect, see serial_port.py)",
    )
    parser.add_argument("-a", "--action_scale", type=float, default=0.25)
    parser.add_argument("-p", type=int, default=30)
    parser.add_argument("-i", type=int, default=0)
    parser.add_argument("-d", type=int, default=0)
    parser.add_argument("-c", "--control_freq", type=int, default=50)
    parser.add_argument("--pitch_bias", type=float, default=0, help="deg")
    parser.add_argument(
        "--controller",
        choices=["xbox", "keyboard", "web", "none"],
        default="xbox",
        help="where walk commands come from: xbox gamepad, keyboard (in this terminal), "
        "web (browser page on --web_port) or none (walk in place, no pause button)",
    )
    parser.add_argument(
        "--web_port", type=int, default=8080, help="port of the web controller page"
    )
    parser.add_argument(
        "--commands",
        action="store_true",
        help="deprecated, kept for compatibility (commands are on unless --controller none)",
    )
    parser.add_argument(
        "--save_obs",
        type=str,
        required=False,
        default=False,
        help="save the run's observations",
    )
    parser.add_argument(
        "--replay_obs",
        type=str,
        required=False,
        default=None,
        help="replay the observations from a previous run (can be from the robot or from mujoco)",
    )
    parser.add_argument("--cutoff_frequency", type=float, default=None)
    parser.add_argument(
        "--voice_chat",
        choices=["server", "qwen"],
        default="server",
        help="voice chat on the web page: server (scripts/voice_server.py on a computer, "
        "voice_server_url) or qwen (Qwen-Omni-Realtime in the cloud, needs "
        "DASHSCOPE_API_KEY and DASHSCOPE_WORKSPACE_ID)",
    )

    args = parser.parse_args()
    pid = [args.p, args.i, args.d]

    print("Done parsing args")
    rl_walk = RLWalk(
        args.onnx_model_path,
        duck_config_path=args.duck_config_path,
        serial_port=args.serial_port,
        action_scale=args.action_scale,
        pid=pid,
        control_freq=args.control_freq,
        commands=args.controller != "none",
        controller=args.controller,
        web_port=args.web_port,
        pitch_bias=args.pitch_bias,
        save_obs=args.save_obs,
        replay_obs=args.replay_obs,
        cutoff_frequency=args.cutoff_frequency,
        voice_chat=args.voice_chat,
    )
    print("Done instantiating RLWalk")
    rl_walk.run()
