"""Voice chat for the duck.

Hold to talk: start() records from the I2S mic; stop() sends the recording
to the voice server on a computer (scripts/voice_server.py), which turns it
into text, asks the chat model and synthesizes the reply. The reply is played
through Speech and the robot actions the model asked for go to on_action.

Call by name: set_wake(True) streams the mic to the server, which waits for
"Vịt ơi", answers "Vịt đang nghe ạ!" and takes the request that follows.
While the robot speaks its mic audio is marked as such: the server only
listens in it for "dừng lại" (stop talking), so the robot does not answer itself.

Everything slow runs in a thread: the control loop never waits.
"""

import base64
import json
import os
import re
import signal
import socket
import subprocess
import tempfile
import time
import urllib.request
from threading import Lock, Thread

MAX_RECORD_S = 15
MIN_RECORD_S = 0.4  # shorter is a stray tap, not speech
MIC_DEVICE = "plughw:CARD=sndrpigooglevoi"
STREAM_PORT = 8766
STREAM_CHUNK = 3200  # bytes: 0.1 s of 16 kHz int16
MUTE_TAIL_S = 0.4  # keep the mic muted a little after speaking (echo)
STOP_WORDS = re.compile(r"^\s*(dừng|đừng lại|ngừng|thôi|im|stop|hủy)\b", re.I)


class VoiceChat:
    def __init__(self, server_url, speech, on_action=None, device=MIC_DEVICE, timeout_s=60.0):
        self.server_url = server_url.rstrip("/")
        self.speech = speech
        # called as on_action(name, args) from a worker thread; returns how many
        # seconds the action takes, so the next one waits for it
        self.on_action = on_action
        self.action_gen = 0  # bumped by each new request: cancels actions still queued
        self.device = device
        self.timeout_s = timeout_s
        self.lock = Lock()
        self.proc = None
        self.wav_path = None
        self.started = 0.0
        self.state = "idle"  # idle, listening, thinking
        self.state_time = 0.0
        self.heard = ""
        self.reply = ""
        self.error = ""
        self.wake = None  # WakeStream while call-by-name is on
        self.mute_until = 0.0
        # Each request (press, typed question, name call) gets a number; an
        # interrupt drops the answers of every request up to the current one
        self.request_id = 0
        self.dropped_id = -1

    def status(self):
        speaking = bool(self.speech is not None and self.speech.speaking)
        if self.state == "thinking" and time.time() - self.state_time > self.timeout_s:
            self.state = "idle"  # the answer never came
        state = self.state
        if state == "idle":
            if speaking:
                state = "speaking"
            elif self.wake is not None:
                state = self.wake.state  # waiting (for the name) or awake
        return {
            "state": state,
            "heard": self.heard,
            "reply": self.reply,
            "error": self.error,
            "wake": self.wake is not None,
        }

    def muted(self):
        """True while the robot speaks, and a moment after."""
        if self.speech is not None and self.speech.speaking:
            self.mute_until = time.time() + MUTE_TAIL_S
            return True
        return time.time() < self.mute_until

    def set_wake(self, on):
        """Turn call-by-name on or off."""
        with self.lock:
            if on and self.wake is None and self.state != "listening":
                self.wake = WakeStream(self)
            elif not on and self.wake is not None:
                self.wake.close()
                self.wake = None

    def start(self):
        """Start recording. Returns False if busy (thinking, speaking, or already listening)."""
        with self.lock:
            if self.state != "idle" or (self.speech is not None and self.speech.speaking):
                return False
            self.action_gen += 1
            self.request_id += 1
            if self.wake is not None:
                # The mic is already streaming: the server records from it
                if not self.wake.control("ptt_start"):
                    self.error = "chưa kết nối được server"
                    return False
                self.state = "listening"
                self.state_time = self.started = time.time()
                self.error = ""
                return True
            fd, self.wav_path = tempfile.mkstemp(suffix=".wav", prefix="duck_listen_")
            os.close(fd)
            # The mic is on the left channel; S32_LE is the I2S native format
            self.proc = subprocess.Popen(
                ["arecord", "-q", "-D", self.device, "-c1", "-r16000", "-f", "S32_LE",
                 "-d", str(MAX_RECORD_S), self.wav_path],
                stdin=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            self.started = time.time()
            self.state = "listening"
            self.error = ""
            started = self.started
        # If the release never comes (page closed, connection lost), stop anyway
        def auto_stop():
            time.sleep(MAX_RECORD_S + 0.5)
            if self.state == "listening" and self.started == started:
                self.stop()

        Thread(target=auto_stop, daemon=True).start()
        return True

    def stop(self):
        """Stop recording and send it off. Returns False if it was not recording."""
        with self.lock:
            if self.state != "listening":
                return False
            if self.wake is not None and self.proc is None:
                self.wake.control("ptt_end")
                self.state = "thinking"
                self.state_time = time.time()
                return True
            proc, path = self.proc, self.wav_path
            duration = time.time() - self.started
            self.proc = None
            self.state = "thinking"
            self.state_time = time.time()
        Thread(target=self._finish, args=(proc, path, duration), daemon=True).start()
        return True

    def interrupt(self):
        """Stop talking and moving now, and drop the rest of the answer (the
        page's stop button, or "dừng lại" heard while the robot speaks)."""
        print("Voice: interrupted")
        self.action_gen += 1
        if self.state == "thinking":
            self.state = "idle"
        self.dropped_id = self.request_id
        if self.speech is not None:
            self.speech.stop()
        if self.on_action is not None:
            try:
                self.on_action("stop", {})
            except Exception as e:
                print("Voice stop failed:", e)

        def tell_server():  # it stops synthesizing the next sentences
            try:
                req = urllib.request.Request(self.server_url + "/interrupt", data=b"{}")
                urllib.request.urlopen(req, timeout=3).close()
            except OSError:
                pass

        Thread(target=tell_server, daemon=True).start()

    def ask_text(self, text):
        """Send typed text to the chat, as if it had been said. Returns False if busy."""
        text = str(text).strip()[:500]
        if STOP_WORDS.match(text) and self.speech is not None and self.speech.speaking:
            self.interrupt()  # "dừng lại" typed while it talks: no need to ask anyone
            return True
        with self.lock:
            if not text or self.state != "idle":
                return False
            self.action_gen += 1
            self.request_id += 1
            self.state = "thinking"
            self.state_time = time.time()
            self.error = ""
        body = json.dumps({"text": text}).encode()
        Thread(
            target=self._ask, args=("/chat_text", body, "application/json"), daemon=True
        ).start()
        return True

    def _finish(self, proc, path, duration):
        try:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)  # arecord then fixes up the WAV header
            try:
                _, err = proc.communicate(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                _, err = proc.communicate()
            if duration < MIN_RECORD_S:
                self.error = "giữ nút lâu hơn khi nói"
                return
            with open(path, "rb") as f:
                wav = f.read()
            if len(wav) < 1000:
                self.error = "không thu được âm thanh: " + err.decode(errors="replace")[-200:]
                return
        except Exception as e:
            print("Voice recording failed:", e)
            self.error = f"lỗi: {e}"[:200]
            return
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass
            if self.error:
                self.state = "idle"
        self._ask("/chat", wav, "audio/wav")

    def _ask(self, endpoint, body, content_type):
        """Send speech or text to the server, then speak and act on the answer."""
        rid = self.request_id
        try:
            t = time.time()
            req = urllib.request.Request(
                self.server_url + endpoint, data=body, headers={"Content-Type": content_type}
            )
            # One JSON object per line: the answer with the first sentence's
            # audio, then the audio of each next sentence as it is synthesized
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                for line in r:
                    if not line.strip():
                        continue
                    event = json.loads(line)
                    if event.get("event") == "audio":
                        if rid > self.dropped_id:
                            self.play(event.get("audio_b64"))
                        continue
                    print(f"Voice: {time.time() - t:.1f}s")
                    self.handle_answer(event, rid)
                    if self.state == "thinking":
                        self.state = "idle"  # the rest is only more speech
        except Exception as e:  # server down, bad answer: report it and stay usable
            print("Voice chat failed:", e)
            self.error = f"lỗi: {e}"[:200]
        finally:
            self.state = "idle"

    def handle_answer(self, answer, rid):
        """Speak the reply and start the actions of a server answer."""
        self.heard = answer.get("heard", "")
        self.reply = answer.get("reply", "")
        actions = answer.get("actions", [])
        print(f"Voice: heard {self.heard!r} -> {self.reply!r} {[a.get('name') for a in actions]}")
        if rid <= self.dropped_id:
            return  # interrupted while it was thinking: say and do nothing
        if answer.get("error"):
            self.error = f"lỗi server: {answer['error']}"[:200]
            return
        if not self.heard:
            self.error = "không nghe rõ"
            return
        self.error = ""
        self.play(answer.get("audio_b64"))
        if actions and self.on_action is not None:
            Thread(target=self._run_actions, args=(actions, self.action_gen), daemon=True).start()

    def play(self, audio_b64):
        audio = base64.b64decode(audio_b64 or "")
        if audio and self.speech is not None:
            self.mute_until = time.time() + 1.0  # until the speech worker starts playing
            self.speech.play_wav(audio)

    def _run_actions(self, actions, gen):
        """One after the other ("look left, then nod"), until a new request."""
        for i, action in enumerate(actions):
            if gen != self.action_gen:
                return
            try:
                duration = self.on_action(action.get("name"), action.get("args") or {})
            except Exception as e:
                print("Voice action failed:", action, e)
                continue
            if i + 1 < len(actions):
                end = time.time() + float(duration or 0)
                while time.time() < end and gen == self.action_gen:
                    time.sleep(0.05)

    def close(self):
        self.set_wake(False)
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                self.proc.kill()


class WakeStream:
    """Streams the mic to the voice server for call-by-name, and acts on what
    the server sends back. Reconnects by itself if the server goes away."""

    def __init__(self, chat):
        self.chat = chat
        self.state = "connecting"  # connecting, waiting (for the name), awake
        self.running = True
        self.sock = None
        self.send_lock = Lock()
        self.proc = None
        host = chat.server_url.split("://", 1)[-1].split("/", 1)[0].split(":")[0]
        self.address = (host, STREAM_PORT)
        Thread(target=self._run, daemon=True).start()

    def close(self):
        self.running = False
        for close in (lambda: self.proc.kill(), lambda: self.sock.close()):
            try:
                close()
            except Exception:
                pass

    def control(self, cmd):
        return self._send(b"C", json.dumps({"cmd": cmd}).encode())

    def _send(self, kind, payload):
        sock = self.sock
        if sock is None:
            return False
        try:
            with self.send_lock:
                sock.sendall(kind + len(payload).to_bytes(4, "big") + payload)
            return True
        except OSError:
            return False

    def _run(self):
        while self.running:
            try:
                sock = socket.create_connection(self.address, timeout=5)
                sock.settimeout(None)
                self.sock = sock
                Thread(target=self._receive, args=(sock,), daemon=True).start()
                self.proc = subprocess.Popen(
                    ["arecord", "-q", "-D", self.chat.device, "-c1", "-r16000",
                     "-f", "S16_LE", "-t", "raw"],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                )
                self.state = "waiting"
                self.chat.error = ""
                print("Voice: listening for its name")
                while self.running:
                    data = self.proc.stdout.read(STREAM_CHUNK)
                    if not data:
                        raise OSError("the mic stopped")
                    # While the robot speaks, the server only listens for "dừng lại"
                    kind = b"S" if self.chat.muted() else b"A"
                    if not self._send(kind, data):
                        raise OSError("server connection lost")
            except OSError as e:
                if self.running:
                    print("Voice stream:", e)
                    self.chat.error = "nghe liên tục: mất kết nối, đang thử lại"
            finally:
                self.state = "connecting"
                for close in (lambda: self.proc.kill(), lambda: self.sock.close()):
                    try:
                        close()
                    except Exception:
                        pass
                self.sock = None
                if self.chat.state in ("listening", "thinking"):
                    self.chat.state = "idle"
            if self.running:
                time.sleep(3)

    def _receive(self, sock):
        chat = self.chat
        try:
            for line in sock.makefile("rb"):
                event = json.loads(line)
                kind = event.get("event")
                if kind == "wake":
                    print("Voice: woke up")
                    chat.request_id += 1
                    chat.action_gen += 1  # called by name: drop what was queued
                    if chat.on_action is not None:
                        chat.on_action("stop", {})
                    self.state = "awake"
                    chat.error = ""
                    chat.play(event.get("audio_b64"))
                elif kind == "heard":
                    chat.action_gen += 1
                    chat.request_id += 1
                    chat.heard, chat.reply = event.get("text", ""), ""
                    chat.state = "thinking"
                    chat.state_time = time.time()
                elif kind == "answer":
                    chat.state = "idle"
                    self.state = "awake"
                    chat.handle_answer(event, chat.request_id)
                elif kind == "audio":  # the next sentence of the answer
                    if chat.request_id > chat.dropped_id:
                        chat.play(event.get("audio_b64"))
                elif kind == "interrupt":  # "dừng lại" while it was speaking
                    chat.interrupt()
                elif kind == "sleep":
                    self.state = "waiting"
        except (OSError, ValueError):
            pass
