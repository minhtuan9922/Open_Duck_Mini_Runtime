"""Voice server for the duck, run on a computer (not on the robot).

The Pi Zero 2W is too small for speech models, so a computer on the same
network does the heavy work:

    robot mic audio -> Whisper (speech to text, Vietnamese)
                    -> chat model (reply + robot actions as tool calls)
                    -> VieNeu-TTS (text to speech)
                    -> back to the robot, which plays the reply and acts

The robot side is mini_bdx_runtime/voice_chat.py and speech.py.

Setup on the computer (CPU only is fine):
    uv venv ~/.virtualenvs/vieneu --python 3.11
    VIRTUAL_ENV=~/.virtualenvs/vieneu uv pip install vieneu faster-whisper openai
Run:
    ~/.virtualenvs/vieneu/bin/python voice_server.py --claude haiku
        Claude through the logged-in Claude Code CLI (no API key). If Claude
        does not answer, llama-server with the local Qwen model is started
        (--llama-server, --llama-model), at startup or on the first failure.
    or: OPENAI_API_KEY=... voice_server.py --model <openai model>

API:
    GET  /health  -> {"ok", "voice", "voices", "chat"}
    POST /tts     {"text", "voice"?} -> audio/wav
    POST /chat    body = WAV from the mic -> lines of JSON: {"event": "answer", "heard",
                  "reply", "actions", "audio_b64" (first sentence)}, then
                  {"event": "audio", "audio_b64"} for each next sentence
    POST /chat_text {"text"} -> the same
    POST /voice   {"voice"} -> the voice for everything from now on (kept in
                  ~/.config/duck_voice_server.json)
    POST /reset   -> forget the conversation

The OpenAI API key stays on this computer; the robot never sees it.
There is no authentication: only run it on a network you trust.
"""

import argparse
import atexit
import base64
import collections
import io
import json
import os
import queue
import socket
import socketserver
import subprocess
import urllib.request
import random
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Lock, Thread

import numpy as np
import soundfile as sf

VOICE_FILE = os.path.expanduser("~/.config/duck_voice_server.json")
MAX_TEXT_CHARS = 1600  # a story of about 250 words
MAX_AUDIO_BYTES = 8 * 1024 * 1024  # ~2 min of 16 kHz 32-bit mono
STT_RATE = 16000
HISTORY_TURNS = 8  # user+assistant pairs kept as context

SOUNDS = ["happy1", "happy2", "happy3", "beep1", "beep2", "lamp", "lamp2", "lamp3", "motor"]

SYSTEM_PROMPT = """Bạn là một chú vịt robot nhỏ hai chân, tên là Vịt.
Bạn nói chuyện với mọi người bằng tiếng Việt, giọng vui vẻ, dễ thương, hơi tinh nghịch.
Câu trả lời của bạn được đọc to qua loa, nên:
- trả lời ngắn, một đến hai câu, tối đa khoảng 30 từ;
- ngoại lệ: khi được nhờ kể chuyện, đọc thơ hay hát, bạn được nói dài, khoảng 120 đến 250 từ,
  chia thành nhiều câu ngắn, mỗi câu dưới 20 từ, để giọng đọc ngắt nghỉ tự nhiên;
- chỉ dùng chữ thường, không dùng emoji, ký hiệu, markdown hay danh sách;
- riêng ba âm thanh [cười], [thở dài], [hắng giọng] thì được viết vào câu, đúng y như vậy,
  và giọng đọc sẽ phát ra tiếng cười, tiếng thở dài, tiếng hắng giọng. Chỉ dùng khi thật hợp
  cảm xúc (vui, được khen, buồn, đói, mệt, sắp nói điều quan trọng), tối đa một lần mỗi câu
  trả lời, và đa số câu trả lời không cần. Ví dụ: "Vịt no rồi [cười], cảm ơn bạn nhé!",
  "[thở dài] Vịt đói quá, cho Vịt ăn đi."
Bạn có thể cử động bằng các công cụ: đi, xoay, bước ngang, nhìn lên xuống trái phải, nghiêng đầu,
gật đầu, lắc đầu, bật tắt hay nháy mắt, phát âm thanh, bật tắt đèn, vẫy ăng-ten, nhảy (lắc lư đầu và vẫy ăng-ten),
đọc mức pin (pin là "thức ăn" của vịt: pin yếu là vịt đói).
Khi đồng ý hãy gật đầu, khi không đồng ý hãy lắc đầu, khi thắc mắc hãy nghiêng đầu.
Khi người dùng nhờ bạn cử động, hãy gọi công cụ phù hợp và vẫn nói một câu ngắn.
Khi vui hay được khen, bạn có thể vẫy ăng-ten hoặc phát âm thanh vui.
Bạn đi chậm và cẩn thận: mỗi lần di chuyển tối đa 5 giây hoặc 20 bước.
Khi người dùng nói số bước ("đi tới ba bước"), dùng tham số steps của move thay cho seconds.
Gật đầu, lắc đầu, nghiêng đầu, vẫy ăng-ten và nhảy thì làm được lâu hơn, tới 30 giây,
khi người dùng nói rõ thời gian (ví dụ "gật đầu 10 giây"); không nói thì làm như bình thường.
Nếu người dùng bảo dừng, hãy gọi công cụ stop.
Kể chuyện: tự sáng tác hoặc kể lại truyện cổ tích, truyện ngụ ngôn Việt Nam bằng lời của bạn,
có mở đầu, diễn biến, kết thúc, hợp với trẻ em; có thể chèn [cười] hay [thở dài] cho sinh động.
Hát: giọng của bạn chỉ đọc được, không hát được giai điệu, nên "hát" là đọc một bài vè hoặc
đồng dao vui do chính bạn sáng tác, có vần, khoảng 8 đến 16 câu ngắn, thường về Vịt;
đừng bao giờ đọc lời bài hát có thật của người khác. Khi hát, gọi thêm công cụ dance
với số giây gần bằng độ dài bài (khoảng 3 giây mỗi câu, tối đa 30 giây)."""

TOOLS = [
    {
        "type": "function",
        "name": "move",
        "description": "Đi hoặc xoay trong vài giây rồi tự dừng.",
        "parameters": {
            "type": "object",
            "properties": {
                "direction": {
                    "type": "string",
                    "enum": ["forward", "backward", "left", "right", "turn_left", "turn_right"],
                    "description": "forward/backward: đi tới/lùi; left/right: bước ngang; turn_left/turn_right: xoay tại chỗ",
                },
                "seconds": {"type": "number", "description": "thời gian, từ 1 đến 5 giây. Bỏ qua khi đã dùng steps"},
                "steps": {
                    "type": "integer",
                    "description": "số bước chân, từ 1 đến 20, khi người dùng nói số bước (\"đi ba bước\"). Có steps thì không cần seconds",
                },
            },
            "required": ["direction"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "stop",
        "description": "Dừng mọi chuyển động ngay.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "type": "function",
        "name": "look",
        "description": "Quay đầu nhìn về một hướng trong vài giây rồi quay lại nhìn thẳng.",
        "parameters": {
            "type": "object",
            "properties": {
                "direction": {
                    "type": "string",
                    "enum": ["up", "down", "left", "right", "tilt_left", "tilt_right", "center"],
                    "description": "up/down: ngẩng/cúi; left/right: quay trái/phải; "
                    "tilt_left/tilt_right: nghiêng đầu; center: nhìn thẳng",
                },
                "seconds": {"type": "number", "description": "thời gian, từ 1 đến 5 giây"},
            },
            "required": ["direction"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "head_gesture",
        "description": "Cử chỉ bằng đầu: nod = gật đầu (đồng ý), shake = lắc đầu (không), "
        "tilt = nghiêng đầu (thắc mắc, dễ thương).",
        "parameters": {
            "type": "object",
            "properties": {
                "gesture": {"type": "string", "enum": ["nod", "shake", "tilt"]},
                "seconds": {"type": "number", "description": "chỉ khi người dùng nói rõ thời gian: từ 1 đến 30 giây"},
            },
            "required": ["gesture"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "eyes",
        "description": "Điều khiển đèn mắt: on = mở mắt (bật), off = nhắm mắt (tắt), "
        "blink = chớp mắt, wink_left/wink_right = nháy mắt trái/phải.",
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["on", "off", "blink", "wink_left", "wink_right"],
                }
            },
            "required": ["mode"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "play_sound",
        "description": "Phát một âm thanh của robot.",
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string", "enum": SOUNDS}},
            "required": ["name"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "battery",
        "description": "Đọc to mức pin còn lại của vịt (phần trăm và vôn). Dùng khi được hỏi "
        "về pin, về việc vịt có đói hay mệt không.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "type": "function",
        "name": "toggle_light",
        "description": "Bật hoặc tắt đèn trên đầu (đổi trạng thái).",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "type": "function",
        "name": "dance",
        "description": "Nhảy tại chỗ: lắc lư đầu theo nhịp và vẫy ăng-ten, chân đứng yên. "
        "Mặc định khoảng 8 giây.",
        "parameters": {
            "type": "object",
            "properties": {"seconds": {"type": "number", "description": "chỉ khi người dùng nói rõ thời gian: từ 1 đến 30 giây"}},
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "wiggle_antennas",
        "description": "Vẫy hai ăng-ten vài giây, thể hiện vui vẻ.",
        "parameters": {
            "type": "object",
            "properties": {"seconds": {"type": "number", "description": "chỉ khi người dùng nói rõ thời gian: từ 1 đến 30 giây"}},
            "additionalProperties": False,
        },
    },
]


# Clear commands are recognized by keywords before the chat model sees them:
# a small local model often picks the wrong tool or none, and this is instant.
_NUMBERS = {"một": 1, "hai": 2, "ba": 3, "bốn": 4, "tư": 4, "năm": 5, "sáu": 6, "bảy": 7,
            "tám": 8, "chín": 9, "mười": 10, "mười lăm": 15, "hai mươi": 20,
            "hai mươi lăm": 25, "ba mươi": 30}
_NUMBER_RE = "|".join(sorted(_NUMBERS, key=len, reverse=True))  # longest first
GESTURE_MAX_S = 30  # nodding, shaking, tilting and antennas can last this long
_OK_REPLIES = ["Okê nè!", "Có ngay!", "Để vịt làm nè!", "Rõ!"]


def _seconds(clause, default=2.0, high=5.0):
    m = re.search(rf"(\d+(?:[.,]\d+)?|{_NUMBER_RE})\s*(giây|giờ|s\b)", clause)
    if m:
        word = m.group(1)
        value = _NUMBERS.get(word) or float(word.replace(",", "."))
        return max(1.0, min(high, float(value)))
    if re.search(r"\b(một chút|một tí|chút|tí)\b", clause):
        return 1.0
    return default


def _move(direction, clause, default=2.0):
    """A move, counted in steps when the user said how many ("lùi ba bước")."""
    m = re.search(rf"(\d+|{_NUMBER_RE})\s*bước", clause)
    if m:
        word = m.group(1)
        steps = _NUMBERS.get(word) or float(word)
        return {"name": "move", "args": {"direction": direction, "steps": int(max(1, min(20, steps)))}}
    return {"name": "move", "args": {"direction": direction, "seconds": _seconds(clause, default)}}


def _timed(name, args, clause):
    """A gesture, lasting as long as the user said ("gật đầu 10 giây"), else its usual length."""
    seconds = _seconds(clause, None, GESTURE_MAX_S)
    return {"name": name, "args": {**args, "seconds": seconds} if seconds else args}


def _side(clause):
    if re.search(r"\btrái\b", clause):
        return "left"
    if re.search(r"\bphải\b", clause):
        return "right"
    return None


def _clause_action(cl):
    """The robot action a short clause asks for, or None."""

    def has(pattern):
        return re.search(pattern, cl) is not None

    side = _side(cl)
    # battery: "pin còn bao nhiêu", "vịt có đói không"
    if has(r"\bpin\b") or has(r"\bđói\b"):
        return {"name": "battery", "args": {}}
    if has(r"\b(dừng|đứng yên|đứng lại|ngừng)\b"):
        return {"name": "stop", "args": {}}
    # eyes
    if has(r"\bmắt\b"):
        if has(r"\b(nhắm|tắt)\b"):
            return {"name": "eyes", "args": {"mode": "off"}}
        if has(r"\b(mở|bật)\b"):
            return {"name": "eyes", "args": {"mode": "on"}}
        if has(r"\bchớp\b"):
            return {"name": "eyes", "args": {"mode": "blink"}}
        if has(r"\bnháy\b"):
            mode = "wink_left" if side == "left" else "wink_right"
            return {"name": "eyes", "args": {"mode": mode}}
    # dance: head and antennas only, the feet stay put
    if has(r"\b(nhảy|nhún|lắc lư|quẩy)\b"):
        return _timed("dance", {}, cl)
    # head
    if has(r"\bgật\b"):
        return _timed("head_gesture", {"gesture": "nod"}, cl)
    if has(r"\blắc đầu\b|\blắc lắc\b"):
        return _timed("head_gesture", {"gesture": "shake"}, cl)
    if has(r"\bnghiêng\b"):
        if side:
            return {"name": "look", "args": {"direction": "tilt_" + side, "seconds": _seconds(cl)}}
        return _timed("head_gesture", {"gesture": "tilt"}, cl)
    if has(r"\b(ngẩng|ngước)\b") or (has(r"\b(nhìn|ngó)\b") and has(r"\blên\b")):
        return {"name": "look", "args": {"direction": "up", "seconds": _seconds(cl)}}
    if has(r"\bcúi\b") or (has(r"\b(nhìn|ngó)\b") and has(r"\bxuống\b")):
        return {"name": "look", "args": {"direction": "down", "seconds": _seconds(cl)}}
    if (has(r"\b(nhìn|ngó)\b") or has(r"\bquay đầu\b")) and side:
        return {"name": "look", "args": {"direction": side, "seconds": _seconds(cl)}}
    if has(r"\bnhìn thẳng\b"):
        return {"name": "look", "args": {"direction": "center", "seconds": 1}}
    # walking
    if has(r"\b(quay|xoay|rẽ)\b") and side:
        return _move("turn_" + side, cl, 1.5)
    if has(r"\b(lùi|đi lui)\b"):
        return _move("backward", cl)
    if has(r"\b(đi tới|tiến|đi thẳng|phía trước|đi lên)\b"):
        return _move("forward", cl)
    if has(r"\b(bước|đi|dịch|qua|sang)\b") and side:
        return _move(side, cl)
    # the rest
    if has(r"\bđèn\b") and has(r"\b(bật|tắt|mở)\b"):
        return {"name": "toggle_light", "args": {}}
    if has(r"\b(ăng ?ten|ăng-ten|râu)\b"):
        return _timed("wiggle_antennas", {}, cl)
    if has(r"\b(bíp|píp)\b"):
        return {"name": "play_sound", "args": {"name": "beep1"}}
    if has(r"\b(kêu|phát âm thanh|tạo tiếng)\b"):
        return {"name": "play_sound", "args": {"name": "happy1"}}
    return None


SELF_SPEAKING = {"battery"}  # actions the robot answers out loud by itself

_FILLER = r"((nhé|nha|đi|nào|ơi|vịt|bạn|giúp|mình|với|xem|thử|cái|nữa)\s*)+"


def parse_commands(text):
    """Actions for a sentence made only of clear commands, else None (then
    the chat model handles it). Clauses: "nhìn trái rồi gật đầu"."""
    if re.search(r"\b(hát|kể|thơ|vè|đồng dao)\b", text.lower()):
        return None  # "vừa hát vừa nhảy": the chat writes the song and calls dance
    parts = re.split(r"[,.;!?]|\brồi\b|\bsau đó\b|\bvà\b|\btiếp theo\b", text.lower())
    clauses = [c.strip() for c in parts]
    clauses = [c for c in clauses if c and not re.fullmatch(_FILLER, c)]
    actions = []
    for clause in clauses:
        action = _clause_action(clause)
        if action is None:
            return None  # part of it is not a command: let the model answer it all
        actions.append(action)
    return actions or None


def _parse_args_json(text):
    try:
        args = json.loads(text or "{}")
    except json.JSONDecodeError:
        return None
    return args if isinstance(args, dict) else None


class LocalChat:
    """A model running on this computer behind an OpenAI-compatible
    chat/completions server, e.g. llama.cpp's llama-server --jinja."""

    name = "local"

    def __init__(self, url, model="local"):
        from openai import OpenAI

        self.client = OpenAI(base_url=url, api_key="none", timeout=120)
        self.model = model
        self.history = []
        # chat/completions wants each tool wrapped as {"type", "function": {...}}
        self.tools = [
            {
                "type": "function",
                "function": {k: t[k] for k in ("name", "description", "parameters")},
            }
            for t in TOOLS
        ]
        try:
            self.client.models.list()
        except Exception as e:
            raise SystemExit(f"Local model server {url} is not answering: {e}")

    def reset(self):
        self.history = []  # one list of messages per turn, so a trim never splits a tool call

    def warm_up(self):
        """The first request processes the system prompt and tools (~10 s on a
        small CPU); llama-server caches that, so do it before anyone talks."""
        self.reply("Xin chào")
        self.reset()

    def reply(self, text):
        turn = [{"role": "user", "content": text}]
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for past in self.history[-HISTORY_TURNS:]:
            messages += past
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages + turn,
            tools=self.tools,
            max_tokens=600,  # stories and songs are long
            temperature=0.6,
        )
        message = response.choices[0].message
        actions, calls = [], []
        for call in message.tool_calls or []:
            args = _parse_args_json(call.function.arguments)
            if args is None:
                continue
            actions.append({"name": call.function.name, "args": args})
            calls.append(call)
        # Small models sometimes write notes like "[wiggle antennas]" instead of
        # speaking: never read those out
        reply = re.sub(r"\[[^\]]*\]|\*[^*]*\*", "", message.content or "").strip()
        # Keep the history in the real tool-call form; a text note would be copied
        assistant = {"role": "assistant", "content": reply}
        if calls:
            assistant["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.function.name, "arguments": c.function.arguments},
                }
                for c in calls
            ]
        turn.append(assistant)
        for c in calls:
            turn.append({"role": "tool", "tool_call_id": c.id, "content": "đã làm xong"})
        self.history.append(turn)
        self.history = self.history[-HISTORY_TURNS:]
        return reply, actions


class ClaudeChat:
    """Claude through the Claude Code CLI (`claude -p`), logged in with the
    user's own claude.ai account: no API key. Each reply starts a short
    `claude` process (about 2-3 s with Haiku); the conversation is kept here
    and sent with every question."""

    name = "claude"

    def __init__(self, model="haiku", timeout_s=45):  # a song takes Haiku ~15 s
        import shutil

        self.exe = shutil.which("claude")
        if not self.exe:
            raise SystemExit("The claude command (Claude Code) is not installed")
        self.model = model
        self.timeout_s = timeout_s
        self.history = []  # (user text, reply) pairs
        self.tool_names = {t["name"] for t in TOOLS}
        tools = "\n".join(
            f"- {t['name']}: {t['description']} args: "
            + json.dumps(t["parameters"]["properties"], ensure_ascii=False)
            for t in TOOLS
        )
        self.system = (
            SYSTEM_PROMPT
            + "\nChỉ trả về đúng một dòng JSON, không gì khác: "
            '{"reply": câu bạn nói, "actions": [{"name": tên công cụ, "args": {...}}]}. '
            "actions để rỗng nếu không cần cử động. Công cụ:\n" + tools
        )

    def reset(self):
        self.history = []

    def reply(self, text):
        prompt = text
        if self.history:
            past = "\n".join(f"Người: {u}\nVịt: {r}" for u, r in self.history[-HISTORY_TURNS:])
            prompt = f"Cuộc trò chuyện trước:\n{past}\n\nNgười vừa nói: {text}"
        result = subprocess.run(
            [
                self.exe, "-p", "--model", self.model, "--output-format", "json",
                "--system-prompt", self.system,
                "--tools", "", "--strict-mcp-config", "--setting-sources", "",
                "--disable-slash-commands", "--no-session-persistence",
                prompt,
            ],
            stdin=subprocess.DEVNULL,  # else claude waits 3 s for piped input
            capture_output=True,
            text=True,
            timeout=self.timeout_s,
            cwd="/tmp",  # no project CLAUDE.md
        )
        out = json.loads(result.stdout or "{}")
        if result.returncode != 0 or out.get("is_error"):
            raise RuntimeError(f"claude failed: {(out.get('result') or result.stderr)[:200]}")
        raw = out.get("result") or ""
        match = re.search(r"\{.*\}", raw, re.S)
        data = json.loads(match.group(0)) if match else {"reply": raw, "actions": []}
        reply = str(data.get("reply") or "").strip()
        actions = [
            {"name": a["name"], "args": a.get("args") if isinstance(a.get("args"), dict) else {}}
            for a in data.get("actions") or []
            if isinstance(a, dict) and a.get("name") in self.tool_names
        ]
        self.history.append((text, reply))
        self.history = self.history[-HISTORY_TURNS:]
        return reply, actions


class LlamaServer:
    """llama-server with the local model, started only when it is needed."""

    def __init__(self, exe, model, port=8081):
        self.exe, self.model, self.port = exe, model, port
        self.url = f"http://127.0.0.1:{port}/v1"
        self.proc = None

    def ready(self):
        try:  # /health answers 200 only once the model is loaded
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2):
                return True
        except Exception:
            return False

    def ensure(self, wait_s=180):
        if self.ready():
            return self.url  # already running (started by hand or earlier)
        if self.proc is None or self.proc.poll() is not None:
            print(f"Starting llama-server with {os.path.basename(self.model)} ...")
            self.proc = subprocess.Popen(
                [self.exe, "-m", self.model, "--host", "127.0.0.1", "--port", str(self.port),
                 "--jinja", "-c", "4096", "-t", "4"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            atexit.register(self.stop)
        deadline = time.time() + wait_s
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with code {self.proc.returncode}")
            if self.ready():
                return self.url
            time.sleep(1)
        raise RuntimeError("llama-server did not get ready in time")

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()


class LocalBackup:
    """The local model, connected (and llama-server started) on first use."""

    name = "local"

    def __init__(self, url=None, llama=None):
        self.url, self.llama, self.chat = url, llama, None

    def start(self, warm=False):
        if self.chat is None:
            url = self.url or self.llama.ensure()
            self.chat = LocalChat(url)
            if warm:
                print("Warming up the local model ...")
                self.chat.warm_up()
        return self

    def reset(self):
        if self.chat:
            self.chat.reset()

    def reply(self, text):
        return self.start().chat.reply(text)


class FallbackChat:
    """Ask the main chat; when it fails (no network, usage limit...) ask the backup."""

    def __init__(self, main, backup):
        self.main, self.backup = main, backup
        self.name = f"{main.name}+{backup.name}"

    def reset(self):
        self.main.reset()
        self.backup.reset()

    def reply(self, text):
        try:
            return self.main.reply(text)
        except Exception as e:
            print(f"{self.main.name} failed ({e}); using {self.backup.name}")
            return self.backup.reply(text)


class EchoChat:
    """Stand-in when there is no API key: repeats what it heard."""

    name = "echo"

    def reply(self, text):
        return f"Bạn vừa nói: {text}", []

    def reset(self):
        pass


class OpenAIChat:
    name = "openai"

    def __init__(self, model):
        from openai import OpenAI

        self.client = OpenAI()  # reads OPENAI_API_KEY
        self.model = model
        self.history = []
        try:
            self.client.models.retrieve(model)
        except Exception as e:
            raise SystemExit(f"OpenAI model {model!r} is not available: {e}")

    def reset(self):
        self.history = []

    def reply(self, text):
        self.history.append({"role": "user", "content": text})
        self.history = self.history[-2 * HISTORY_TURNS :]
        response = self.client.responses.create(
            model=self.model,
            instructions=SYSTEM_PROMPT,
            input=self.history,
            tools=TOOLS,
        )
        actions = []
        for item in response.output:
            if item.type == "function_call":
                try:
                    args = json.loads(item.arguments or "{}")
                except json.JSONDecodeError:
                    continue
                actions.append({"name": item.name, "args": args})
        reply = (response.output_text or "").strip()
        # Keep the history as plain text, with a note of what the robot did
        note = ", ".join(a["name"] for a in actions)
        self.history.append(
            {"role": "assistant", "content": reply + (f" [đã làm: {note}]" if note else "")}
        )
        return reply, actions


def clean_audio(wav_bytes):
    """Mic WAV -> float32 mono at 16 kHz: DC removed, speech brought up.

    The SPH0645 has a large DC offset and a low level (speech at ~1% of full
    scale), so remove the offset first, then normalize."""
    import soxr
    from scipy.signal import lfilter

    audio, rate = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=True)
    audio = audio[:, 0]
    audio = audio[int(0.1 * rate) :]  # the mic needs ~0.1 s to settle
    audio = audio - audio.mean()
    # first-order high-pass at ~80 Hz: hum, handling noise, leftover offset
    a = np.exp(-2 * np.pi * 80 / rate)
    out = lfilter([a, -a], [1.0, -a], audio).astype(np.float32)
    if rate != STT_RATE:
        out = soxr.resample(out, rate, STT_RATE)
    peak = np.abs(out).max()
    if peak > 1e-6:
        out = out * min(0.7 / peak, 200.0)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Always-on listening ("Vịt ơi"): the robot streams its mic over TCP.
#
# Frames, robot -> server: 1 byte kind + 4 bytes big-endian length + payload.
#   b"A": 16 kHz mono int16 audio. All zeros while the robot speaks (its mic is
#         muted then), so its own voice never wakes it.
#   b"C": JSON control, {"cmd": "ptt_start"} / {"cmd": "ptt_end"} for the
#         hold-to-talk button, which shares this stream when it is on.
# Events, server -> robot: one JSON object per line:
#   {"event": "wake", "audio_b64"}  heard its name: plays "Vịt đang nghe ạ!"
#   {"event": "heard", "text"}      got a request, thinking
#   {"event": "answer", "heard", "reply", "actions", "audio_b64"}
#   {"event": "sleep"}              no more follow-up: back to waiting for its name

FRAME = 480  # 30 ms at 16 kHz
# Whisper leans toward the words of its prompt: the robot's name and commands
STT_PROMPT = (
    "Vịt ơi, gật đầu đi. Lắc đầu. Nhìn trái, nhìn phải. Đi tới hai giây. "
    "Lùi lại. Quay trái. Dừng lại. Chớp mắt. Bật đèn."
)
MIN_SPEECH_RMS = 0.0004  # after the high-pass; the SPH0645 is quiet
FOLLOW_S = 8.0  # after an answer, listen this long without needing the name
WAKE_REPLY = "Vịt đang nghe ạ!"
# Said while the robot speaks: it stops and drops the rest of its answer
STOP_RE = re.compile(r"\b(dừng lại|đừng lại|đứng lại|dừng|ngừng|thôi|im đi|im lặng|stop)\b", re.I)
# Whisper hears "vịt ơi" in many ways; "con vịt ơi" too
WAKE_RE = re.compile(r"\b(?:con\s+)?(?:vịt|việt|vít|vích|vịch|bịt|vị)\s*(?:ơi|ới|ời|ơ|à)\b")
# What Whisper makes up from noise, learned from YouTube subtitles
HALLUCINATIONS = re.compile(
    r"subscribe|đăng ký kênh|đăng kí kênh|theo dõi kênh|ghiền mì gõ|cảm ơn các bạn đã|"
    r"hẹn gặp lại các bạn|like và share|video hấp dẫn",
    re.IGNORECASE,
)


class Segmenter:
    """Cuts a live mic stream into utterances with an energy gate that
    follows the background level."""

    def __init__(self, end_silence_s=0.6, max_s=10.0, pre_s=0.3):
        a = np.exp(-2 * np.pi * 80 / STT_RATE)  # 80 Hz high-pass: DC and hum
        self.b, self.a = [a, -a], [1.0, -a]
        self.zi = np.zeros(1)
        self.buf = np.zeros(0, np.float32)
        self.noise = None
        self.pre = collections.deque(maxlen=int(pre_s * STT_RATE / FRAME))
        self.end_frames = int(end_silence_s * STT_RATE / FRAME)
        self.max_frames = int(max_s * STT_RATE / FRAME)
        self.reset()

    def reset(self):
        self.current = None
        self.loud_run = 0
        self.quiet_run = 0
        self.pre.clear()

    @property
    def in_speech(self):
        return self.current is not None

    def feed(self, samples):
        """Returns the utterances this audio completed (float32 arrays)."""
        from scipy.signal import lfilter

        y, self.zi = lfilter(self.b, self.a, samples, zi=self.zi)
        self.buf = np.concatenate([self.buf, y.astype(np.float32)])
        done = []
        while len(self.buf) >= FRAME:
            frame, self.buf = self.buf[:FRAME], self.buf[FRAME:]
            utterance = self._frame(frame)
            if utterance is not None:
                done.append(utterance)
        return done

    def _frame(self, frame):
        rms = float(np.sqrt(np.mean(frame**2))) + 1e-9
        if self.noise is None:
            self.noise = rms
        loud = rms > max(3.0 * self.noise, MIN_SPEECH_RMS)
        if self.current is None:
            # follow the background: fast down, slowly up (steady noise like
            # the servos raises it, a voice does not)
            self.noise += (0.05 if rms < self.noise else 0.003) * (rms - self.noise)
            self.pre.append(frame)
            self.loud_run = self.loud_run + 1 if loud else 0
            if self.loud_run >= 3:  # 90 ms of sound: someone may be speaking
                self.current = list(self.pre)
                self.quiet_run = 0
            return None
        self.current.append(frame)
        self.quiet_run = 0 if loud else self.quiet_run + 1
        if self.quiet_run >= self.end_frames or len(self.current) >= self.max_frames:
            utterance = np.concatenate(self.current)
            self.reset()
            return utterance
        return None


def strip_wake(text):
    """(heard the name?, the rest of the sentence)."""
    low = text.lower()
    m = WAKE_RE.search(low)
    if not m:
        return False, text
    rest = low[m.end():]
    rest = re.sub(r"^[\s,.!?…]+|[\s,.!?…]+$", "", rest)
    return True, rest


def _recv_exact(sock, n):
    data = b""
    while len(data) < n:
        chunk = sock.recv(n - len(data))
        if not chunk:
            raise ConnectionError("closed")
        data += chunk
    return data


# Non-verbal sounds VieNeu-TTS v3 plays when the text has them, e.g.
# "Vịt no rồi [cười], cảm ơn bạn nhé!". Other [..] are dropped.
SOUND_CUES = ("cười", "thở dài", "hắng giọng")
_CUE_RE = re.compile(r"\[([^\[\]]{1,20})\]")


def keep_cues(text):
    """Keep only the known sound cues, written the way the TTS expects."""
    cues = []

    def one(m):
        cue = m.group(1).strip().lower()
        if cue not in SOUND_CUES:
            return ""
        cues.append(f"[{cue}]")
        return f"\x00{len(cues) - 1}\x00"

    text = _CUE_RE.sub(one, text).replace("[", "").replace("]", "")  # stray brackets
    return re.sub("\x00(\\d+)\x00", lambda m: cues[int(m.group(1))], text)


def without_cues(text):
    """The text to show or compare with what was heard: no [cười] and the like."""
    text = _CUE_RE.sub("", text)
    text = re.sub(r"\s+([,.!?;:])", r"\1", re.sub(r"\s+", " ", text)).strip()
    return text.lstrip(",.;: ").strip()


def split_sentences(text, min_words=4, max_words=25):
    """Pieces to synthesize one by one: the robot starts speaking after the
    first. Long sentences are cut at commas; very short ones are joined to the
    next, so the voice does not stop every two words."""
    pieces = []
    for sentence in re.split(r"(?<=[.!?…])\s+", text.strip()):
        if len(sentence.split()) > max_words:
            pieces += re.split(r"(?<=[,;:])\s+", sentence)
        elif sentence:
            pieces.append(sentence)
    merged, buf = [], ""
    for piece in pieces:
        buf = f"{buf} {piece}".strip()
        if len(buf.split()) >= min_words:
            merged.append(buf)
            buf = ""
    if buf:
        merged.append(buf)
    return merged or [text]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--voice", default="Adam bựa", help="default VieNeu preset voice")
    parser.add_argument("--whisper", default="small", help="faster-whisper model size")
    parser.add_argument("--model", default=None, help="OpenAI model for the chat")
    parser.add_argument(
        "--llm-url",
        default=None,
        help="use a local model instead of OpenAI: its OpenAI-compatible URL, "
        "e.g. http://127.0.0.1:8081/v1 for llama-server",
    )
    parser.add_argument(
        "--claude",
        default=None,
        metavar="MODEL",
        help="chat with Claude through the logged-in Claude Code CLI, e.g. haiku; "
        "with --llm-url the local model is the backup",
    )
    parser.add_argument(
        "--llama-server",
        default=os.path.expanduser("~/llama.cpp/llama-b13132/llama-server"),
        help="llama-server binary, started when Claude does not answer",
    )
    parser.add_argument(
        "--llama-model",
        default=os.path.expanduser("~/models/qwen2.5-3b-instruct-q4_k_m.gguf"),
        help="GGUF model for llama-server",
    )
    parser.add_argument("--llama-port", type=int, default=8081)
    parser.add_argument("--no-chat", action="store_true", help="TTS only, no mic chat")
    parser.add_argument(
        "--stream-port", type=int, default=8766, help="TCP port for the robot's always-on mic"
    )
    args = parser.parse_args()

    from vieneu import Vieneu  # slow imports: keep --help fast

    print("Loading VieNeu-TTS ...")
    t = time.time()
    # fp32 on purpose: int8 needs a CPU with VNNI and garbles audio without it
    tts = Vieneu()
    presets = tts.list_preset_voices()
    voices = [v[1] for v in presets]
    # e.g. "⭐ Adam bựa — Nam · Bắc · Phong cách tự nhiên", shown on the robot's page
    voice_labels = {name: label for label, name in presets}
    if args.voice not in voices:
        raise SystemExit(f"Unknown voice {args.voice!r}. Voices: {', '.join(voices)}")
    tts_rate = getattr(tts, "sample_rate", 48000)
    print(f"  {time.time() - t:.1f}s, voice {args.voice!r}, {tts_rate} Hz")
    # The voice picked on the robot's page; kept across restarts
    current = {"voice": args.voice}
    try:
        with open(VOICE_FILE) as f:
            saved = json.load(f).get("voice")
        if saved in voices:
            current["voice"] = saved
            print(f"  voice picked on the page: {saved!r}")
    except (OSError, ValueError):
        pass

    stt = chat = None
    if not args.no_chat:
        from faster_whisper import WhisperModel

        print(f"Loading Whisper {args.whisper} ...")
        t = time.time()
        stt = WhisperModel(args.whisper, device="cpu", compute_type="int8")
        print(f"  {time.time() - t:.1f}s")
        backup = None
        if args.llm_url:
            backup = LocalBackup(url=args.llm_url)
        elif os.path.exists(args.llama_server) and os.path.exists(args.llama_model):
            backup = LocalBackup(llama=LlamaServer(args.llama_server, args.llama_model, args.llama_port))
        claude = None
        if args.claude:
            claude = ClaudeChat(args.claude)
            print(f"Checking Claude ({args.claude}) ...")
            try:
                claude.reply("Xin chào")
                claude.reset()
            except Exception as e:
                print(f"Claude is not answering ({e})")
                claude = None
        if claude:
            # llama-server starts only if Claude fails later
            chat = FallbackChat(claude, backup) if backup else claude
        elif args.model and os.environ.get("OPENAI_API_KEY"):
            chat = OpenAIChat(args.model)
        elif backup:
            chat = backup.start(warm=True)
        else:
            print("No chat model: the chat only echoes what it hears")
            chat = EchoChat()
        detail = {
            "openai": args.model,
            "local": args.llm_url,
            "claude": args.claude,
            "claude+local": f"{args.claude}, local model as backup",
        }.get(chat.name)
        print(f"Chat: {chat.name}" + (f" ({detail})" if detail else ""))

    lock = Lock()  # one request at a time: models are not shared safely
    stt_lock = Lock()  # Whisper alone: "dừng lại" is listened for while TTS runs
    cancel = Event()  # set by an interrupt: stop synthesizing the answer
    spoken = {"reply": ""}  # the answer being spoken, to not take its words as a stop

    def synthesize(text, voice):
        audio = np.asarray(tts.infer(text, voice=voice), dtype=np.float32)
        buf = io.BytesIO()
        sf.write(buf, audio, tts_rate, format="WAV", subtype="PCM_16")
        return buf.getvalue(), len(audio) / tts_rate

    def transcribe(audio, prompt=STT_PROMPT):
        """Speech (float32, 16 kHz, offset already removed) to text. Lock held."""
        peak = np.abs(audio).max()
        if peak > 1e-6:
            audio = audio * min(0.7 / peak, 200.0)
        with stt_lock:
            segments, _ = stt.transcribe(
                audio.astype(np.float32),
                language="vi",
                beam_size=1,
                vad_filter=True,
                initial_prompt=prompt,
            )
            segments = list(segments)  # decoding happens here, under the lock
        texts = []
        for seg in segments:
            # noise turned into words: unsure and probably not speech
            if seg.no_speech_prob > 0.6 and seg.avg_logprob < -0.8:
                continue
            if HALLUCINATIONS.search(seg.text):
                continue
            # Whisper sometimes reads its prompt back from noise
            words = seg.text.strip(" .,!?").lower()
            if len(words) > 15 and words in prompt.lower():
                continue
            texts.append(seg.text.strip())
        return " ".join(texts).strip()

    def answer(heard, t0, t1, emit):
        """Chat and speech for what was heard (or typed). Lock held.
        emit() gets {"event": "answer", ...} with the first sentence's audio,
        then {"event": "audio", ...} for each next sentence, as each is ready."""
        actions = parse_commands(heard)
        if actions is not None:
            # the robot says its battery level itself: no "Okê" before it
            reply = "" if all(a["name"] in SELF_SPEAKING for a in actions) else random.choice(_OK_REPLIES)
        else:
            reply, actions = chat.reply(heard)
        # Emoji and symbols would be read out oddly or garble the TTS;
        # [cười], [thở dài], [hắng giọng] are kept for the voice
        reply = keep_cues(re.sub(r"[^\w\s.,!?;:'\"()%\[\]-]", "", reply))
        reply = re.sub(r"\s+", " ", reply).strip()
        if not without_cues(reply):
            reply = ""  # only a laugh: say something real instead
        if actions and all(a["name"] in SELF_SPEAKING for a in actions):
            reply = ""  # the robot speaks for these: nothing to synthesize
        elif actions and not reply:
            reply = "Okê nè!"  # small models often act without saying anything
        elif not reply:
            reply = "Hả, bạn nói lại được không?"
        t2 = time.time()
        if not reply:
            emit({"event": "answer", "heard": heard, "reply": "", "actions": actions,
                  "audio_b64": "", "parts": 0})
            print(f"STT {t1 - t0:.1f}s, chat {t2 - t1:.1f}s | heard {heard!r} -> "
                  f"{[a['name'] for a in actions]} (the robot speaks)")
            return
        shown = without_cues(reply)  # the page and the stop listener get plain words
        spoken["reply"] = shown
        cancel.clear()
        pieces = split_sentences(reply[:MAX_TEXT_CHARS])
        t_first = t2
        for i, piece in enumerate(pieces):
            if cancel.is_set():
                print(f"Interrupted: {len(pieces) - i} of {len(pieces)} parts not synthesized")
                break
            wav, _ = synthesize(piece, current["voice"])
            audio_b64 = base64.b64encode(wav).decode()
            if i == 0:
                t_first = time.time()
                emit({"event": "answer", "heard": heard, "reply": shown, "actions": actions,
                      "audio_b64": audio_b64, "parts": len(pieces)})
            else:
                emit({"event": "audio", "audio_b64": audio_b64})
        t3 = time.time()
        print(
            f"STT {t1 - t0:.1f}s, chat {t2 - t1:.1f}s, TTS first {t_first - t2:.1f}s "
            f"all {t3 - t2:.1f}s ({len(pieces)} parts) | "
            f"heard {heard!r} -> {reply!r} {[a['name'] for a in actions]}"
        )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, content_type="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code, obj):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode())

        def _stream_answer(self, heard, t0, t1):
            """One JSON object per line, sent as each sentence is synthesized."""
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()  # no length: the answer ends when the connection closes
            self.close_connection = True

            def emit(obj):
                self.wfile.write(json.dumps(obj, ensure_ascii=False).encode() + b"\n")
                self.wfile.flush()

            try:
                answer(heard, t0, t1, emit)
            except Exception as e:  # headers are gone: tell the robot in a line
                print("Error:", repr(e))
                emit({"event": "answer", "heard": heard, "error": repr(e)})

        def _body(self, limit):
            length = int(self.headers.get("Content-Length", 0))
            if length > limit:
                raise ValueError("body too large")
            return self.rfile.read(length)

        def do_GET(self):
            if self.path == "/health":
                self._json(
                    200,
                    {
                        "ok": True,
                        "voice": current["voice"],
                        "voices": voices,
                        "voice_labels": voice_labels,
                        "chat": chat.name if chat else None,
                    },
                )
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            try:
                if self.path == "/tts":
                    self._tts()
                elif self.path == "/chat":
                    self._chat()
                elif self.path == "/chat_text":
                    self._chat(typed=True)
                elif self.path == "/voice":  # the voice for everything from now on
                    data = json.loads(self._body(4096) or b"{}")
                    voice = data.get("voice")
                    if voice not in voices:
                        raise ValueError(f"unknown voice {voice!r}")
                    current["voice"] = voice
                    try:
                        os.makedirs(os.path.dirname(VOICE_FILE), exist_ok=True)
                        with open(VOICE_FILE, "w") as f:
                            json.dump({"voice": voice}, f, ensure_ascii=False)
                    except OSError as e:
                        print("Could not save the voice:", e)
                    print(f"Voice: {voice!r}")
                    self._json(200, {"ok": True, "voice": voice})
                elif self.path == "/interrupt":  # no lock: it must get through at once
                    cancel.set()
                    self._json(200, {"ok": True})
                elif self.path == "/reset":
                    if chat:
                        chat.reset()
                    self._json(200, {"ok": True})
                else:
                    self._json(404, {"error": "not found"})
            except ValueError as e:
                self._json(400, {"error": str(e)})
            except Exception as e:  # keep serving; tell the robot what went wrong
                print("Error:", repr(e))
                self._json(500, {"error": repr(e)})

        def _tts(self):
            data = json.loads(self._body(16384) or b"{}")
            text = str(data.get("text", "")).strip()[:MAX_TEXT_CHARS]
            voice = data.get("voice") or current["voice"]
            if not text:
                raise ValueError("empty text")
            if voice not in voices:
                raise ValueError(f"unknown voice {voice!r}")
            t0 = time.time()
            with lock:
                wav, dur = synthesize(text, voice)
            print(f"TTS {time.time() - t0:.2f}s for {dur:.2f}s: {text[:60]!r}")
            self._send(200, wav, "audio/wav")

        def _chat(self, typed=False):
            if chat is None:
                raise ValueError("chat is off (--no-chat)")
            if typed:  # text typed on the controller page: no speech to recognize
                data = json.loads(self._body(16384) or b"{}")
                heard = str(data.get("text", "")).strip()[:MAX_TEXT_CHARS]
                if not heard:
                    raise ValueError("empty text")
                with lock:
                    t0 = time.time()
                    self._stream_answer(heard, t0, t0)
                return
            wav_in = self._body(MAX_AUDIO_BYTES)
            if not wav_in:
                raise ValueError("no audio")
            with lock:
                t0 = time.time()
                heard = transcribe(clean_audio(wav_in))
                t1 = time.time()
                if not heard:
                    print(f"STT {t1 - t0:.1f}s: (nothing heard)")
                    self._json(200, {"heard": "", "reply": "", "actions": [], "audio_b64": ""})
                    return
                self._stream_answer(heard, t0, t1)

    wake_wavs = {}  # "Vịt đang nghe ạ!" in each voice, made once

    def wake_wav():
        voice = current["voice"]
        if voice not in wake_wavs:
            with lock:
                wake_wavs[voice] = synthesize(WAKE_REPLY, voice)[0]
        return wake_wavs[voice]

    if chat is not None:
        wake_wav()

    class StreamHandler(socketserver.BaseRequestHandler):
        """One robot's always-on mic: waits for its name, then for a request."""

        def send(self, obj):
            with self.send_lock:  # the main loop and the stop listener both send
                self.request.sendall(json.dumps(obj, ensure_ascii=False).encode() + b"\n")

        def listen_for_stop(self, chunks):
            """Audio from while the robot speaks: only "dừng lại" counts. Its
            own voice is in there too, so the answer's words are not taken."""
            # The robot's voice is loud and nonstop here, so an energy gate
            # would take it for background: look at overlapping windows instead
            window, hop = int(3.0 * STT_RATE), int(2.0 * STT_RATE)
            buf, fresh, last = np.zeros(0, np.float32), 0, 0.0
            while True:
                item = chunks.get()
                if item is None:
                    return
                ts, payload = item
                if ts - last > 1.0:
                    buf, fresh = np.zeros(0, np.float32), 0  # a new answer: start fresh
                last = ts
                samples = np.frombuffer(payload, "<i2").astype(np.float32) / 32768.0
                buf = np.concatenate([buf, samples])[-window:]
                fresh += len(samples)
                if fresh < hop or len(buf) < hop or chunks.qsize() > 10:
                    continue  # (falling behind: skip to the newest audio)
                fresh = 0
                text = transcribe(buf - buf.mean(), "Dừng lại! Thôi, im đi.")
                if not text:
                    continue
                said = {w.lower() for w in STOP_RE.findall(text)}
                own = {w.lower() for w in STOP_RE.findall(spoken["reply"])}
                if said - own:
                    print(f"Stream: stop heard while speaking ({text!r})")
                    cancel.set()
                    self.send({"event": "interrupt"})
                else:
                    print(f"Stream: while speaking, ignored {text!r}")

        def handle(self):
            peer = self.client_address[0]
            print(f"Stream: {peer} connected")
            frames = queue.Queue()
            speaking = queue.Queue()  # audio from while the robot speaks
            self.send_lock = Lock()
            Thread(target=self.listen_for_stop, args=(speaking,), daemon=True).start()

            def reader():
                try:
                    while True:
                        kind, length = _recv_exact(self.request, 1), int.from_bytes(
                            _recv_exact(self.request, 4), "big"
                        )
                        if length > 1_000_000:
                            raise ValueError("frame too large")
                        payload = _recv_exact(self.request, length)
                        if kind == b"S":
                            speaking.put((time.time(), payload))
                            payload = b""  # the main loop only needs to know
                        frames.put((time.time(), kind, payload))
                except (OSError, ValueError, ConnectionError):
                    frames.put(None)
                    speaking.put(None)

            Thread(target=reader, daemon=True).start()
            self.segmenter = Segmenter()
            self.state = "waiting"  # or "listening": no name needed
            self.listen_left = 0.0
            self.busy_until = 0.0  # drop audio that arrived while thinking
            ptt = None  # audio of a hold-to-talk press
            last_log = time.time()
            try:
                while True:
                    item = frames.get()
                    if item is None:
                        break
                    ts, kind, payload = item
                    if kind == b"C":
                        cmd = json.loads(payload or b"{}").get("cmd")
                        if cmd == "ptt_start":
                            ptt = []
                            self.segmenter.reset()
                        elif cmd == "ptt_end" and ptt is not None:
                            audio = np.concatenate(ptt) if ptt else np.zeros(0, np.float32)
                            ptt = None
                            if len(audio) > 0.4 * STT_RATE:
                                audio = audio - audio.mean()
                                self.utterance(audio, direct=True)
                            else:
                                self.send({"event": "answer", "heard": ""})
                        continue
                    if kind == b"S":  # the robot is speaking: its words are not requests
                        self.segmenter.reset()
                        continue
                    if kind != b"A" or ts < self.busy_until:
                        continue
                    samples = np.frombuffer(payload, "<i2").astype(np.float32) / 32768.0
                    if ptt is not None:
                        ptt.append(samples)
                        continue
                    if not samples.any():  # the robot is speaking: its mic is muted
                        self.segmenter.reset()
                        continue
                    if self.state == "listening":
                        self.listen_left -= len(samples) / STT_RATE
                    for utt in self.segmenter.feed(samples):
                        self.utterance(utt)
                    if (
                        self.state == "listening"
                        and self.listen_left <= 0
                        and not self.segmenter.in_speech
                    ):
                        self.state = "waiting"
                        self.send({"event": "sleep"})
                    if time.time() - last_log > 30:
                        last_log = time.time()
                        print(f"Stream: background level {self.segmenter.noise:.5f}")
            except OSError:
                pass
            print(f"Stream: {peer} disconnected")

        def utterance(self, audio, direct=False):
            """direct: a hold-to-talk request, no name needed."""
            t0 = time.time()
            prompt = "Vịt ơi." if self.state == "waiting" and not direct else None
            with lock:
                text = transcribe(audio, prompt or STT_PROMPT)
            t1 = time.time()
            if not text:
                if direct:  # the robot waits for an answer to a button press
                    self.send({"event": "answer", "heard": ""})
                return
            woke, rest = strip_wake(text)
            if self.state == "waiting" and not direct and not woke:
                print(f"Stream: {len(audio) / STT_RATE:.1f}s, not for me: {text!r}")
                return
            # "vịt ơi" alone (or a word or two of filler): answer and wait for the request
            if woke and (
                not rest or (len(re.findall(r"\w+", rest)) < 2 and parse_commands(rest) is None)
            ):
                print(f"Stream: woke up ({text!r}, STT {t1 - t0:.1f}s)")
                self.send({"event": "wake", "audio_b64": base64.b64encode(wake_wav()).decode()})
                self.busy_until = time.time()  # what came meanwhile was before the answer
                self.segmenter.reset()
                self.state = "listening"
                self.listen_left = FOLLOW_S
                return
            request = rest if woke else text
            self.send({"event": "heard", "text": request})
            with lock:
                try:
                    answer(request, t0, t1, self.send)
                except Exception as e:  # chat or TTS failed: the robot must not wait forever
                    print("Error:", repr(e))
                    self.send({"event": "answer", "heard": request, "error": repr(e)})
            self.busy_until = time.time()
            self.state = "listening"  # follow-ups need no name
            self.listen_left = FOLLOW_S
            self.segmenter.reset()

    if chat is not None:
        # the robot's mic connection can leave the port in TIME_WAIT after a restart
        socketserver.ThreadingTCPServer.allow_reuse_address = True
        stream_server = socketserver.ThreadingTCPServer((args.host, args.stream_port), StreamHandler)
        stream_server.daemon_threads = True
        Thread(target=stream_server.serve_forever, daemon=True).start()
        print(f"Always-on mic stream on tcp://{args.host}:{args.stream_port}")

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Voice server on http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
