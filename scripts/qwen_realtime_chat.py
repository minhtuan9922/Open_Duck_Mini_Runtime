"""Talk with the duck through Qwen-Omni-Realtime (Alibaba Cloud Model Studio).

A standalone voice chat, run on the robot (or any Linux computer with a mic and
a speaker): the mic is streamed to the model over a WebSocket, which hears,
thinks and answers out loud in one step. No voice server on a computer needed.

    robot mic -> 16 kHz PCM -> wss://...maas.aliyuncs.com -> 24 kHz PCM -> speaker

The model decides itself when you have finished talking (server VAD).

Setup (Model Studio, international site, Singapore region):
    export DASHSCOPE_API_KEY=...        # an API key of the Singapore region
    export DASHSCOPE_WORKSPACE_ID=...   # the workspace ID, part of the endpoint
Run:
    python qwen_realtime_chat.py
    python qwen_realtime_chat.py --voice Tina --gain 30

Not at the same time as the walk script: both use the mic and the speaker.
The key is read from the environment and never printed or written anywhere.
Only Python's standard library, numpy and this repo's mini_bdx_runtime are needed.
In the walk instead: v2_rl_walk_mujoco.py --controller web --voice_chat qwen
"""

import argparse
import base64
import json
import os
import queue
import ssl
import subprocess
import sys
import threading
import time

from mini_bdx_runtime.qwen_realtime import (
    CHUNK, IN_RATE, MIC_DEVICE, MODEL, MUTE_TAIL_S, OUT_RATE, Mic, WebSocket, load_credentials,
)
from mini_bdx_runtime.qwen_realtime import endpoint as workspace_endpoint
SPEAKER_DEVICE = "default"

INSTRUCTIONS = """Bạn là một chú vịt robot nhỏ hai chân, tên là Vịt.
Bạn luôn nói tiếng Việt, giọng vui vẻ, dễ thương, hơi tinh nghịch.
Câu trả lời được đọc to qua loa, nên trả lời ngắn, một đến hai câu,
không dùng emoji, ký hiệu hay danh sách.
Khi được nhờ kể chuyện, đọc thơ hay hát, bạn được nói dài hơn, khoảng một phút,
với những câu ngắn; bài hát là bài vè vui do chính bạn sáng tác, không đọc lời bài hát có thật."""


# The WebSocket client, the mic and the credentials are shared with the walk
# script's voice chat (mini_bdx_runtime/qwen_realtime.py).


class Speaker:
    """aplay fed from a queue, so the WebSocket reader never waits on audio."""

    def __init__(self, device):
        self.device = device
        self.queue = queue.Queue()
        self.until = 0.0  # when what was queued will have been played
        self.proc = None
        self.lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True).start()

    def _start(self):
        return subprocess.Popen(
            ["aplay", "-q", "-D", self.device, "-c1", f"-r{OUT_RATE}", "-f", "S16_LE", "-t", "raw"],
            stdin=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )

    def play(self, pcm):
        with self.lock:
            self.until = max(self.until, time.time()) + len(pcm) / (2 * OUT_RATE)
        self.queue.put(pcm)

    def busy(self):
        return time.time() < self.until + MUTE_TAIL_S

    def stop(self):
        """Drop what has not been played yet."""
        with self.lock:
            self.until = 0.0
            while not self.queue.empty():
                self.queue.get_nowait()
            if self.proc is not None:
                self.proc.kill()
                self.proc = None

    def _run(self):
        while True:
            pcm = self.queue.get()
            with self.lock:
                if self.proc is None or self.proc.poll() is not None:
                    self.proc = self._start()
                proc = self.proc
            try:
                proc.stdin.write(pcm)
                proc.stdin.flush()
            except (BrokenPipeError, OSError):
                pass  # stopped meanwhile


def endpoint(args):
    if args.url:
        return args.url
    workspace = load_credentials()[1]
    if not workspace:
        sys.exit("Set DASHSCOPE_WORKSPACE_ID (or give --url): qwen3.8 models need the "
                 "workspace's own endpoint")
    return workspace_endpoint(workspace, args.model, args.region)


def session_config(args):
    return {
        "modalities": ["text", "audio"],
        "instructions": args.instructions,
        "audio": {
            "input": {"format": {"type": "pcm", "sample_rate": IN_RATE, "sample_format": "s16le",
                                 "channels": 1, "packing": "interleaved", "channel_layout": "mono"}},
            "output": {"voice": args.voice, "format": {"type": "pcm", "sample_rate": OUT_RATE}},
        },
        "turn_detection": {"type": "server_vad", "threshold": args.vad_threshold,
                           "silence_duration_ms": args.silence_ms},
        "input_audio_transcription": {"model": "qwen3-asr-flash-realtime"},
        "temperature": 0.6,
    }


def run_session(args, mic, speaker):
    """One connection, until it closes (the server ends sessions after 120 min)."""
    key = load_credentials()[0]
    ws = WebSocket(endpoint(args), {"Authorization": f"Bearer {key}"})
    try:
        event = ws.recv_json()
        if event.get("type") != "session.created":
            raise ConnectionError(f"expected session.created, got {event}")
        ws.send_json({"type": "session.update", "session": session_config(args)})
        while True:
            event = ws.recv_json()
            if event.get("type") == "session.updated":
                break
            if event.get("type") == "error":
                raise ConnectionError(f"session.update refused: {event.get('error')}")
        print(f"Connected ({args.model}, voice {args.voice}). Nói đi, Ctrl+C để thoát.", flush=True)

        stop = threading.Event()

        def stream_mic():
            silence = b"\x00" * CHUNK
            try:
                while not stop.is_set():
                    pcm = mic.read()
                    # while the duck speaks its own voice must not reach the model
                    if speaker.busy() and not args.barge_in:
                        pcm = silence
                    ws.send_json({"type": "input_audio_buffer.append",
                                  "audio": base64.b64encode(pcm).decode()})
            except (OSError, ConnectionError) as e:
                if not stop.is_set():
                    print("Mic stream stopped:", e, flush=True)
                    ws.close()

        threading.Thread(target=stream_mic, daemon=True).start()
        reply = []
        try:
            while True:
                event = ws.recv_json()
                kind = event.get("type", "")
                if kind == "response.audio.delta":
                    speaker.play(base64.b64decode(event["delta"]))
                elif kind == "input_audio_buffer.speech_started":
                    if args.barge_in and speaker.busy():
                        speaker.stop()  # talked over the duck: it stops and listens
                    print("… (đang nghe)", flush=True)
                elif kind == "conversation.item.input_audio_transcription.completed":
                    print(f"Bạn: {event.get('transcript', '').strip()}", flush=True)
                elif kind == "response.audio_transcript.delta":
                    reply.append(event.get("delta", ""))
                elif kind == "response.done":
                    text = "".join(reply).strip()
                    reply = []
                    usage = (event.get("response") or {}).get("usage") or {}
                    if text:
                        print(f"Vịt: {text}", flush=True)
                    if args.verbose and usage:
                        print(f"   tokens in {usage.get('input_tokens')} out {usage.get('output_tokens')}",
                              flush=True)
                elif kind == "error":
                    err = event.get("error") or {}
                    print(f"Error: {err.get('code')} {err.get('message')}", flush=True)
                elif args.verbose:
                    print("  ", kind, flush=True)
        finally:
            stop.set()
    finally:
        ws.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--region", default="ap-southeast-1", help="ap-southeast-1 (Singapore) or cn-beijing")
    parser.add_argument("--url", default=None, help="full wss:// endpoint instead of workspace + region")
    parser.add_argument("--voice", default="Tina", help="Qwen-Omni voice (see the Model Studio voice list)")
    parser.add_argument("--instructions", default=INSTRUCTIONS, help="system prompt")
    parser.add_argument("--mic", default=MIC_DEVICE, help="ALSA capture device")
    parser.add_argument("--speaker", default=SPEAKER_DEVICE, help="ALSA playback device")
    parser.add_argument("--gain", type=float, default=30.0,
                        help="mic gain after removing its offset (the SPH0645 is quiet)")
    parser.add_argument("--vad-threshold", type=float, default=0.5, help="server VAD threshold, -1..1")
    parser.add_argument("--silence-ms", type=int, default=800, help="silence that ends a turn, 200..6000")
    parser.add_argument("--barge-in", action="store_true",
                        help="keep listening while the duck speaks, to interrupt it "
                        "(needs a mic that does not hear the speaker much)")
    parser.add_argument("--verbose", action="store_true", help="print every event and token use")
    args = parser.parse_args()

    if not load_credentials()[0]:
        sys.exit("Set DASHSCOPE_API_KEY (a Model Studio API key of the same region), "
                 "in the environment or ~/.dashscope.env")

    mic = Mic(args.mic, args.gain)
    speaker = Speaker(args.speaker)
    delay = 2
    try:
        while True:
            started = time.time()
            try:
                run_session(args, mic, speaker)
            except (ConnectionError, OSError, ssl.SSLError, json.JSONDecodeError) as e:
                print("Disconnected:", e, flush=True)
                status = str(e).split(" ")[3:4] if str(e).startswith("handshake refused") else []
                if status in (["401"], ["403"], ["404"]):
                    sys.exit("The key, the workspace or the model was refused: check them")
            if mic.proc.poll() is not None:
                sys.exit("The mic stopped")
            # back off when connecting keeps failing (rate limit: close code 1007)
            delay = 2 if time.time() - started > 60 else min(delay * 2, 60)
            print(f"Reconnecting in {delay} s ...", flush=True)
            time.sleep(delay)
    except KeyboardInterrupt:
        pass
    finally:
        speaker.stop()
        mic.close()


if __name__ == "__main__":
    main()
