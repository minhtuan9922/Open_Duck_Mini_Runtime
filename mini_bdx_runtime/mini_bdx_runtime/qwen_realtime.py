"""Voice chat with Qwen-Omni-Realtime (Alibaba Cloud Model Studio), in the walk.

The robot's mic goes straight to the model over a WebSocket; the model answers
out loud and calls the robot's actions (walk, nod, dance...) as tools. No voice
server on a computer is needed. The same interface as VoiceChat, so the web
page's buttons work unchanged:

    hold to talk (start/stop)   the mic is sent while held; on release the turn
                                is committed and the model answers
    call by name (set_wake)     always listening: the model's own voice
                                detection decides when a turn ends
    interrupt                   stop talking and moving now

Typed text is not accepted by this model (it answers data_inspection_failed),
so ask_text only explains that.

Credentials, read from the environment, else from ~/.dashscope.env
("export NAME=value" lines; keep it chmod 600):
    DASHSCOPE_API_KEY        a Model Studio API key of the region
    DASHSCOPE_WORKSPACE_ID   the workspace ID, part of the qwen3.8 endpoint
They are never printed.
"""

import base64
import io
import json
import os
import queue
import re
import socket
import ssl
import struct
import subprocess
import threading
import time
import urllib.parse
import wave
from collections import deque

import numpy as np

MODEL = "qwen3.8-omni-flash-realtime"
REGION = "ap-southeast-1"  # Singapore
IN_RATE = 16000  # the model takes 16 kHz mono s16le
OUT_RATE = 24000  # and answers in 24 kHz mono s16le
CHUNK = 3200  # bytes of mic audio per message: 0.1 s
PREROLL_CHUNKS = 3  # sent before a hold-to-talk turn, for the first syllable
MIN_TURN_S = 0.4  # shorter is a stray tap, not speech
MUTE_TAIL_S = 0.4  # keep the mic muted a little after the robot speaks (echo)
PLAY_CHUNK_S = 0.4  # answer audio is played in pieces this long
MAX_TOOL_ROUNDS = 3  # tool calls answered in a row before the model must speak
MIC_DEVICE = "plughw:CARD=sndrpigooglevoi"
CREDENTIALS_FILE = os.path.expanduser("~/.dashscope.env")

TOOLS = json.load(open(os.path.join(os.path.dirname(__file__), "qwen_tools.json"), encoding="utf-8"))

INSTRUCTIONS = """Bạn là một chú vịt robot nhỏ hai chân, tên là Vịt.
Bạn nói chuyện với mọi người bằng tiếng Việt, giọng vui vẻ, dễ thương, hơi tinh nghịch.
Câu trả lời của bạn được đọc to qua loa, nên:
- trả lời ngắn, một đến hai câu, tối đa khoảng 30 từ;
- ngoại lệ: khi được nhờ kể chuyện, đọc thơ hay hát, bạn được nói dài, khoảng một phút, với những câu ngắn;
- không dùng emoji, ký hiệu hay danh sách.
Bạn có thể cử động bằng các công cụ: đi, xoay, bước ngang, nhìn lên xuống trái phải, nghiêng đầu,
gật đầu, lắc đầu, bật tắt hay nháy mắt, phát âm thanh, bật tắt đèn, vẫy ăng-ten, nhảy (lắc lư đầu
và vẫy ăng-ten), đọc mức pin (pin là "thức ăn" của vịt: pin yếu là vịt đói).
Khi người dùng nhờ bạn cử động, hãy gọi công cụ phù hợp; sau khi công cụ trả kết quả, nói một câu ngắn
về việc bạn đang làm (đừng nói là đã làm xong).
Khi người dùng nói số bước ("đi tới ba bước", "lùi hai bước"), dùng tham số steps của move,
không dùng seconds; khi nói số giây thì dùng seconds. Mỗi lần đi tối đa 20 bước.
Chỉ di chuyển khi nghe rõ người dùng nói tiếng Việt và nói rõ hướng: "lùi" luôn là đi lùi (backward),
"tới", "thẳng", "tiến" là đi tới (forward). Nếu nghe không rõ, nghe ra tiếng nước ngoài, tiếng ồn
hoặc không chắc hướng, đừng gọi công cụ move: hãy hỏi lại một câu ngắn.
Khi đồng ý hãy gật đầu, khi không đồng ý hãy lắc đầu, khi thắc mắc hãy nghiêng đầu.
Khi vui hay được khen, bạn có thể vẫy ăng-ten hoặc phát âm thanh vui.
Bạn đi chậm và cẩn thận: mỗi lần di chuyển tối đa 5 giây.
Gật đầu, lắc đầu, nghiêng đầu, vẫy ăng-ten và nhảy thì làm được lâu hơn, tới 30 giây,
khi người dùng nói rõ thời gian; không nói thì làm như bình thường.
Nếu người dùng bảo dừng, hãy gọi công cụ stop.
Kể chuyện: tự sáng tác hoặc kể lại truyện cổ tích Việt Nam bằng lời của bạn, hợp với trẻ em.
Hát: bạn đọc một bài vè hoặc đồng dao vui do chính bạn sáng tác, có vần, thường về Vịt; đừng bao giờ
đọc lời bài hát có thật của người khác. Khi hát, gọi thêm công cụ dance với số giây gần bằng độ dài bài
(tối đa 30 giây)."""

STOP_WORDS = re.compile(r"^\s*(dừng lại|dừng|thôi|im đi|stop)\b", re.IGNORECASE)


def load_credentials():
    """(api key, workspace id) from the environment or CREDENTIALS_FILE."""
    values = {k: os.environ.get(k, "").strip() for k in ("DASHSCOPE_API_KEY", "DASHSCOPE_WORKSPACE_ID")}
    if not all(values.values()) and os.path.exists(CREDENTIALS_FILE):
        if os.stat(CREDENTIALS_FILE).st_mode & 0o077:
            print(f"Warning: {CREDENTIALS_FILE} can be read by others: chmod 600 it")
        with open(CREDENTIALS_FILE, encoding="utf-8") as f:
            for line in f:
                m = re.match(r"\s*(?:export\s+)?(DASHSCOPE_API_KEY|DASHSCOPE_WORKSPACE_ID)\s*=\s*(.*)", line)
                if m and not values[m.group(1)]:
                    values[m.group(1)] = m.group(2).strip().strip("'\"")
    return values["DASHSCOPE_API_KEY"], values["DASHSCOPE_WORKSPACE_ID"]


def endpoint(workspace, model=MODEL, region=REGION):
    """qwen3.8 models are served only on the workspace's own host."""
    return (f"wss://{workspace}.{region}.maas.aliyuncs.com/api-ws/v1/realtime"
            f"?model={urllib.parse.quote(model)}")


# ---------------------------------------------------------------------------
# A small WebSocket client (RFC 6455) on the standard library: the Pi's
# Python has no WebSocket package, and this needs only text frames.


class WebSocket:
    def __init__(self, url, headers, timeout=15):
        u = urllib.parse.urlsplit(url)
        if u.scheme not in ("wss", "ws"):
            raise ValueError("only wss:// (or ws:// for local tests) URLs")
        secure = u.scheme == "wss"
        raw = socket.create_connection((u.hostname, u.port or (443 if secure else 80)), timeout=timeout)
        self.sock = ssl.create_default_context().wrap_socket(raw, server_hostname=u.hostname) if secure else raw
        self.send_lock = threading.Lock()
        self._buf = b""
        key = base64.b64encode(os.urandom(16)).decode()
        path = u.path + ("?" + u.query if u.query else "")
        lines = [
            f"GET {path} HTTP/1.1",
            f"Host: {u.hostname}",
            "Upgrade: websocket",
            "Connection: Upgrade",
            f"Sec-WebSocket-Key: {key}",
            "Sec-WebSocket-Version: 13",
        ] + [f"{k}: {v}" for k, v in headers.items()]
        self.sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode())
        head = self._read_until(b"\r\n\r\n").decode("latin-1")
        status = head.split("\r\n", 1)[0]
        if " 101 " not in status + " ":
            # the body usually says why (bad key, unknown model or workspace)
            body = self._buf[:500].decode("utf-8", "replace")
            raise ConnectionError(f"handshake refused: {status} {body}".strip())
        self.sock.settimeout(None)

    def _read_until(self, marker):
        while marker not in self._buf:
            data = self.sock.recv(4096)
            if not data:
                raise ConnectionError("closed during the handshake")
            self._buf += data
        head, self._buf = self._buf.split(marker, 1)
        return head

    def _read(self, n):
        while len(self._buf) < n:
            data = self.sock.recv(max(65536, n - len(self._buf)))
            if not data:
                raise ConnectionError("connection closed")
            self._buf += data
        out, self._buf = self._buf[:n], self._buf[n:]
        return out

    def _send_frame(self, opcode, payload):
        n = len(payload)
        head = bytes([0x80 | opcode])
        if n < 126:
            head += bytes([0x80 | n])
        elif n < 65536:
            head += bytes([0x80 | 126]) + struct.pack(">H", n)
        else:
            head += bytes([0x80 | 127]) + struct.pack(">Q", n)
        mask = os.urandom(4)
        # client frames are masked: XOR with the 4-byte key, done as one big int
        key = int.from_bytes((mask * (n // 4 + 1))[:n], "big")
        masked = (int.from_bytes(payload, "big") ^ key).to_bytes(n, "big") if n else b""
        with self.send_lock:
            self.sock.sendall(head + mask + masked)

    def send_json(self, obj):
        self._send_frame(0x1, json.dumps(obj, ensure_ascii=False).encode())

    def recv_json(self):
        """The next text message as a dict; answers pings; raises on close."""
        message = b""
        while True:
            b0, b1 = self._read(2)
            opcode, n = b0 & 0x0F, b1 & 0x7F
            if n == 126:
                n = struct.unpack(">H", self._read(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", self._read(8))[0]
            mask = self._read(4) if b1 & 0x80 else None
            payload = self._read(n)
            if mask:
                payload = bytes(c ^ mask[i % 4] for i, c in enumerate(payload))
            if opcode == 0x8:
                code = struct.unpack(">H", payload[:2])[0] if len(payload) >= 2 else 1005
                raise ConnectionError(f"closed by the server ({code} {payload[2:].decode('utf-8', 'replace')})")
            if opcode == 0x9:
                self._send_frame(0xA, payload)
                continue
            if opcode in (0x1, 0x0):
                message += payload
                if b0 & 0x80:
                    return json.loads(message)

    def close(self):
        try:
            self._send_frame(0x8, struct.pack(">H", 1000))
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass


# ---------------------------------------------------------------------------


class Mic:
    """arecord at 16 kHz with the SPH0645's DC offset removed and the speech
    brought up (it records speech at ~1% of full scale)."""

    def __init__(self, device=MIC_DEVICE, gain=30.0):
        self.gain = gain
        self.proc = subprocess.Popen(
            ["arecord", "-q", "-D", device, "-c1", f"-r{IN_RATE}", "-f", "S16_LE", "-t", "raw"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )
        self.proc.stdout.read(CHUNK)  # the mic needs ~0.1 s to settle
        self.dc = None  # the mic's offset, followed slowly

    def read(self):
        data = self.proc.stdout.read(CHUNK)
        if len(data) < CHUNK:
            raise OSError("the mic stopped")
        x = np.frombuffer(data, dtype="<i2").astype(np.float32)
        mean = float(x.mean())
        # a slow average (time constant ~2 s) so speech itself is not removed
        self.dc = mean if self.dc is None else self.dc + 0.05 * (mean - self.dc)
        return np.clip((x - self.dc) * self.gain, -32768, 32767).astype("<i2").tobytes()

    def close(self):
        self.proc.kill()


class Player:
    """Plays the streamed answer: through pygame when the walk script has its
    mixer up (one channel kept for it, pieces queued back to back), else aplay."""

    def __init__(self):
        self.pending = b""
        self.until = 0.0  # when what was handed over will have been played
        self.queue = queue.Queue()
        self.lock = threading.Lock()
        self.gen = 0  # bumped by stop(): pieces from before are dropped
        self.channel = None
        self.aplay = None
        threading.Thread(target=self._run, daemon=True).start()

    def play(self, pcm):
        self.pending += pcm
        if len(self.pending) >= PLAY_CHUNK_S * 2 * OUT_RATE:
            self.flush()

    def flush(self):
        pcm, self.pending = self.pending, b""
        if pcm:
            with self.lock:
                self.until = max(self.until, time.time()) + len(pcm) / (2 * OUT_RATE)
                self.queue.put((self.gen, pcm))

    def busy(self, tail=MUTE_TAIL_S):
        return bool(self.pending) or time.time() < self.until + tail

    def stop(self):
        with self.lock:
            self.gen += 1
            self.pending = b""
            self.until = 0.0
        if self.channel is not None:
            self.channel.stop()
        if self.aplay is not None:
            self.aplay.kill()
            self.aplay = None

    def _mixer(self):
        try:
            import pygame

            if pygame.mixer.get_init():
                if self.channel is None:
                    # one more channel, kept for the answer: channel 0 is
                    # reserved, Sound.play() for sound effects picks the others
                    pygame.mixer.set_num_channels(pygame.mixer.get_num_channels() + 1)
                    pygame.mixer.set_reserved(1)
                    self.channel = pygame.mixer.Channel(0)
                return pygame
        except ImportError:
            pass
        return None

    def _run(self):
        while True:
            gen, pcm = self.queue.get()
            if gen != self.gen:
                continue
            pygame = self._mixer()
            try:
                if pygame is not None:
                    buf = io.BytesIO()
                    with wave.open(buf, "wb") as w:
                        w.setnchannels(1)
                        w.setsampwidth(2)
                        w.setframerate(OUT_RATE)
                        w.writeframes(pcm)
                    buf.seek(0)
                    sound = pygame.mixer.Sound(file=buf)  # resampled to the mixer's rate
                    # one piece playing and one queued: back to back, no gap
                    while self.channel.get_queue() is not None and gen == self.gen:
                        time.sleep(0.02)
                    if gen != self.gen:
                        continue
                    if self.channel.get_busy():
                        self.channel.queue(sound)
                    else:
                        self.channel.play(sound)
                else:
                    if self.aplay is None or self.aplay.poll() is not None:
                        self.aplay = subprocess.Popen(
                            ["aplay", "-q", "-c1", f"-r{OUT_RATE}", "-f", "S16_LE", "-t", "raw"],
                            stdin=subprocess.PIPE, stderr=subprocess.DEVNULL,
                        )
                    self.aplay.stdin.write(pcm)
                    self.aplay.stdin.flush()
            except Exception as e:  # a stopped aplay, a mixer error: keep the thread
                if gen == self.gen:
                    print("Qwen voice: playing failed:", e)


class RealtimeVoice:
    """Hold-to-talk, always-listening and interrupt, like VoiceChat, with the
    model answering itself. on_action(name, args) runs a robot action and
    returns how long it takes; battery_status() gives the battery's status."""

    def __init__(self, on_action=None, battery_status=None, voice="Tina", mic_device=MIC_DEVICE,
                 gain=30.0, model=MODEL, region=REGION, instructions=INSTRUCTIONS, url=None):
        self.on_action = on_action
        self.battery_status = battery_status
        self.voice = voice
        self.model = model
        self.region = region
        self.instructions = instructions
        self.url = url
        self.state = "idle"  # idle, listening (held), thinking
        self.state_time = 0.0
        self.heard = ""
        self.reply = ""
        self.error = ""
        self.wake = False
        self.online = None  # None until the first try, then whether connected
        self.ws = None
        self.lock = threading.Lock()
        self.running = True
        self.player = Player()
        self.mic_device, self.gain = mic_device, gain
        self.sent_bytes = 0  # mic audio of the turn being held
        self.preroll = deque(maxlen=PREROLL_CHUNKS)
        self.response_id = None
        self.dropped_responses = set()
        self.response_audio = False
        self.response_calls = 0
        self.call_outputs = []  # tool results, sent once their response is done
        self.tool_rounds = 0
        self.actions = queue.Queue()
        self.action_gen = 0
        threading.Thread(target=self._connection_loop, daemon=True).start()
        threading.Thread(target=self._mic_loop, daemon=True).start()
        threading.Thread(target=self._action_worker, daemon=True).start()

    # -- the page's interface ------------------------------------------------

    @property
    def speaking(self):
        return self.player.busy(tail=0.0)

    def muted(self):
        return self.player.busy()

    def status(self):
        if self.state == "thinking" and time.time() - self.state_time > 30:
            self.state = "idle"  # the answer never came
        if self.state == "listening":
            state = "listening"
        elif self.speaking:
            state = "speaking"
        elif self.state == "thinking":
            state = "thinking"
        elif self.wake and self.online:
            state = "open"
        else:
            state = "idle"
        return {"state": state, "heard": self.heard, "reply": self.reply,
                "error": self.error, "wake": self.wake}

    def start(self):
        """Hold to talk: start sending the mic. Interrupts the robot if it is
        talking. Returns False when not connected."""
        if not self.online:
            self.error = "chưa kết nối được Qwen"
            return False
        if self.wake:
            return True  # already listening all the time
        if self.speaking or self.state == "thinking":
            self.interrupt()
        with self.lock:
            self.action_gen += 1
            self.state = "listening"
            self.state_time = time.time()
            self.sent_bytes = 0
            self.heard = self.reply = self.error = ""
            for pcm in list(self.preroll):  # the first syllable, said before the press
                self._send_audio(pcm)
        return True

    def stop(self):
        """Released: end the turn and ask for the answer."""
        with self.lock:
            if self.state != "listening":
                return
            long_enough = self.sent_bytes / (2 * IN_RATE) >= MIN_TURN_S + PREROLL_CHUNKS * 0.1
            self.state = "thinking" if long_enough else "idle"
            self.state_time = time.time()
        if long_enough:
            self.tool_rounds = 0
            self._send({"type": "input_audio_buffer.commit"})
            self._send({"type": "response.create"})
        else:
            self._send({"type": "input_audio_buffer.clear"})

    def set_wake(self, on):
        """Always listening: the model's voice detection ends each turn."""
        self.wake = bool(on)
        if self.state == "listening":
            self.state = "idle"
        self._send({"type": "session.update", "session": {"turn_detection": self._turn_detection()}})

    def ask_text(self, text):
        if STOP_WORDS.match(str(text)) and (self.speaking or self.state == "thinking"):
            self.interrupt()
            return True
        self.error = "Qwen chỉ nghe giọng nói: giữ 🎤 để nói, hoặc bật 👂"
        return False

    def interrupt(self):
        """Stop talking and moving now, and drop the rest of the answer."""
        print("Qwen voice: interrupted")
        self.action_gen += 1
        while not self.actions.empty():
            self.actions.get_nowait()
        self.player.stop()
        if self.response_id is not None and (self.state == "thinking" or self.speaking):
            self.dropped_responses.add(self.response_id)
            self._send({"type": "response.cancel"})
        if self.state == "thinking":
            self.state = "idle"
        if self.on_action is not None:
            try:
                self.on_action("stop", {})
            except Exception as e:
                print("Qwen voice: stop failed:", e)

    def close(self):
        self.running = False
        self.player.stop()
        ws = self.ws
        if ws is not None:
            ws.close()

    # -- connection -----------------------------------------------------------

    def _turn_detection(self):
        return {"type": "server_vad", "threshold": 0.5, "silence_duration_ms": 800} if self.wake else None

    def _send(self, obj):
        ws = self.ws
        if ws is None:
            return False
        try:
            ws.send_json(obj)
            return True
        except OSError:
            return False

    def _send_audio(self, pcm):
        if self._send({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm).decode()}):
            self.sent_bytes += len(pcm)

    def _connection_loop(self):
        delay = 2
        while self.running:
            key, workspace = load_credentials()
            if not key or (not workspace and not self.url):
                self.online = False
                self.error = "chưa có DASHSCOPE_API_KEY / DASHSCOPE_WORKSPACE_ID"
                print("Qwen voice: no credentials (DASHSCOPE_API_KEY, DASHSCOPE_WORKSPACE_ID)")
                return
            started = time.time()
            try:
                ws = WebSocket(self.url or endpoint(workspace, self.model, self.region),
                               {"Authorization": f"Bearer {key}"})
                event = ws.recv_json()
                if event.get("type") != "session.created":
                    raise ConnectionError(f"expected session.created, got {event.get('type')}")
                ws.send_json({"type": "session.update", "session": {
                    "modalities": ["text", "audio"],
                    "instructions": self.instructions,
                    "audio": {
                        "input": {"format": {"type": "pcm", "sample_rate": IN_RATE, "sample_format": "s16le",
                                             "channels": 1, "packing": "interleaved",
                                             "channel_layout": "mono"}},
                        "output": {"voice": self.voice, "format": {"type": "pcm", "sample_rate": OUT_RATE}},
                    },
                    "turn_detection": self._turn_detection(),
                    "input_audio_transcription": {"model": "qwen3-asr-flash-realtime"},
                    "tools": TOOLS,
                    "temperature": 0.6,
                }})
                self.ws = ws
                self.online = True
                if self.error.startswith("mất kết nối"):
                    self.error = ""
                print(f"Qwen voice: connected ({self.model}, voice {self.voice})")
                while self.running:
                    self._handle(ws.recv_json())
            except (OSError, ConnectionError, ValueError, ssl.SSLError) as e:
                message = str(e).replace(key, "***").replace(workspace or "\0", "<workspace>")
                print("Qwen voice: disconnected:", message[:300])
                if self.running:
                    self.error = "mất kết nối Qwen, đang thử lại"
            finally:
                self.online = False
                ws, self.ws = self.ws, None
                if ws is not None:
                    ws.close()
                if self.state != "idle":
                    self.state = "idle"
            if not self.running:
                return
            # back off when connecting keeps failing (rate limit: close code 1007)
            delay = 2 if time.time() - started > 60 else min(delay * 2, 60)
            time.sleep(delay)

    def _handle(self, event):
        kind = event.get("type", "")
        if kind == "response.created":
            self.response_id = (event.get("response") or {}).get("id")
            self.response_audio = False
            self.response_calls = 0
            self.call_outputs = []
        elif kind == "response.audio.delta":
            if self.response_id in self.dropped_responses:
                return
            self.response_audio = True
            self.player.play(base64.b64decode(event.get("delta", "")))
        elif kind == "response.audio.done":
            if self.response_id not in self.dropped_responses:
                self.player.flush()
        elif kind == "response.audio_transcript.done":
            if self.response_id not in self.dropped_responses:
                self.reply = event.get("transcript", "").strip()
                print(f"Qwen voice: Vịt: {self.reply!r}")
        elif kind == "conversation.item.input_audio_transcription.completed":
            self.heard = event.get("transcript", "").strip()
            print(f"Qwen voice: heard {self.heard!r}")
        elif kind == "input_audio_buffer.speech_started":
            if self.wake:
                self.heard = self.reply = ""
                self.tool_rounds = 0
        elif kind == "input_audio_buffer.speech_stopped":
            if self.wake:
                self.state = "thinking"
                self.state_time = time.time()
        elif kind == "response.function_call_arguments.done":
            if self.response_id in self.dropped_responses:
                return
            self.response_calls += 1
            output = self._tool(event.get("name", ""), event.get("arguments") or "{}")
            # sending the result while the response is still running gave
            # "Unknown function call id": the call item is not stored yet
            self.call_outputs.append((event.get("call_id"), output))
        elif kind == "response.done":
            self.player.flush()
            dropped = self.response_id in self.dropped_responses
            self.dropped_responses.discard(self.response_id)
            outputs, self.call_outputs = self.call_outputs, []
            if dropped:
                outputs = []
            for call_id, output in outputs:
                self._send({"type": "conversation.item.create", "item": {
                    "type": "function_call_output", "call_id": call_id, "output": output}})
            # a response that only called tools: now let the model say something
            if (outputs and not self.response_audio
                    and self.tool_rounds < MAX_TOOL_ROUNDS):
                self.tool_rounds += 1
                self._send({"type": "response.create"})
                return
            if self.state == "thinking":
                self.state = "idle"
        elif kind == "error":
            err = event.get("error") or {}
            code = err.get("code", "")
            if code == "data_inspection_failed":
                self.error = "Qwen từ chối câu này (bộ lọc nội dung), nói lại thử nhé"
            elif code != "response_cancel_not_active":
                self.error = f"Qwen: {err.get('message') or code}"[:200]
            print("Qwen voice: error", code, err.get("message"))
            if self.state == "thinking":
                self.state = "idle"

    # -- tools ------------------------------------------------------------------

    def _tool(self, name, arguments):
        """Run one tool call; the text returned is what the model is told."""
        try:
            args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments)
        except (ValueError, TypeError):
            args = {}
        print("Qwen voice: tool", name, args)
        status = self.battery_status() if self.battery_status is not None else None
        if name == "battery":
            if not status:
                return "Chưa đo được pin: Vịt cần đứng yên vài giây rồi mới đo được."
            text = f"Pin còn khoảng {status['percent']} phần trăm ({status['voltage']:.1f} vôn)."
            if status.get("hungry"):
                text += " Vịt đang đói (pin yếu): không đi được, cần sạc."
            elif status["percent"] < 30:
                text += " Sắp đói rồi."
            return text
        if name == "move" and status and status.get("hungry"):
            return "Không làm được: Vịt đang đói (pin yếu) nên không đi được, cần sạc pin."
        if not any(t["function"]["name"] == name for t in TOOLS):
            return f"Không có công cụ {name}."
        if name == "stop":
            self.action_gen += 1
            while not self.actions.empty():
                self.actions.get_nowait()
            # right now: the worker may be busy waiting for a walk to end
            if self.on_action is not None:
                try:
                    self.on_action("stop", {})
                except Exception as e:
                    print("Qwen voice: stop failed:", e)
            return "Đã dừng."
        self.actions.put((self.action_gen, name, args))
        return "Đang làm (chưa xong)."

    def _action_worker(self):
        while True:
            gen, name, args = self.actions.get()
            if gen != self.action_gen or self.on_action is None:
                continue
            try:
                seconds = float(self.on_action(name, args) or 0.0)
            except Exception as e:
                print(f"Qwen voice: action {name} failed:", e)
                continue
            # the next action waits for this one, unless interrupted
            end = time.time() + seconds
            while time.time() < end and gen == self.action_gen:
                time.sleep(0.05)

    # -- mic ------------------------------------------------------------------

    def _mic_loop(self):
        while self.running:
            try:
                mic = Mic(self.mic_device, self.gain)
            except OSError as e:
                print("Qwen voice: no mic:", e)
                return
            try:
                while self.running:
                    pcm = mic.read()
                    if self.state == "listening":
                        self._send_audio(pcm)
                    elif self.wake and self.ws is not None:
                        # its own voice must not reach the model
                        self._send_audio(b"\x00" * CHUNK if self.muted() else pcm)
                    else:
                        self.preroll.append(pcm)
            except OSError as e:
                print("Qwen voice: mic stopped:", e)
                time.sleep(1)
            finally:
                mic.close()
