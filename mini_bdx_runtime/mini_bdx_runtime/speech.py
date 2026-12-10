"""Speech for the duck: text in, voice out of the robot's speaker.

The text goes to a voice server on a computer (scripts/voice_server.py), which
sends back a WAV; this module plays it. say() returns at once: requests are
queued and spoken one after the other by a worker thread, so the control loop
never waits on the network.

Playback goes through pygame.mixer when it is already set up (the Sounds
module keeps the sound card open, so aplay would find it busy), and through
aplay otherwise.
"""

import io
import json
import queue
import subprocess
import tempfile
import time
import urllib.request
from threading import Thread

MAX_QUEUE = 10  # older requests are dropped rather than piling up (a reply comes in sentences)


class Speech:
    def __init__(self, server_url, voice=None, timeout_s=30.0):
        self.server_url = server_url.rstrip("/")
        self.voice = voice
        self.timeout_s = timeout_s
        self.speaking = False  # True while audio is playing (e.g. to mute a mic)
        self.playing = None  # pygame channel or aplay process now playing
        self.queue = queue.Queue(maxsize=MAX_QUEUE)
        Thread(target=self._worker, daemon=True).start()

    def say(self, text):
        """Queue text to be spoken. Returns False if it was dropped."""
        text = str(text).strip()
        if not text:
            return False
        try:
            self.queue.put_nowait(text)
            return True
        except queue.Full:
            print("Speech: queue full, dropping:", text[:60])
            return False

    def play_wav(self, wav_bytes):
        """Queue audio that is already synthesized (e.g. a voice chat reply)."""
        if not wav_bytes:
            return False
        try:
            self.queue.put_nowait(bytes(wav_bytes))
            return True
        except queue.Full:
            print("Speech: queue full, dropping a reply")
            return False

    def stop(self):
        """Drop everything queued and cut off what is playing now."""
        while True:
            try:
                self.queue.get_nowait()
                self.queue.task_done()
            except queue.Empty:
                break
        playing = self.playing
        try:
            if isinstance(playing, subprocess.Popen):
                playing.terminate()
            elif playing is not None:
                playing.stop()
        except Exception:
            pass

    def health(self):
        """The server's /health answer, or None if it can't be reached."""
        try:
            with urllib.request.urlopen(self.server_url + "/health", timeout=3) as r:
                return json.load(r)
        except OSError:
            return None

    def _synthesize(self, text):
        body = {"text": text}
        if self.voice:
            body["voice"] = self.voice
        req = urllib.request.Request(
            self.server_url + "/tts",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            return r.read()

    def _play(self, wav_bytes):
        try:
            import pygame

            if pygame.mixer.get_init():
                sound = pygame.mixer.Sound(file=io.BytesIO(wav_bytes))
                channel = sound.play()
                self.playing = channel
                while channel is not None and channel.get_busy():
                    time.sleep(0.05)
                self.playing = None
                return
        except ImportError:
            pass
        with tempfile.NamedTemporaryFile(suffix=".wav") as f:
            f.write(wav_bytes)
            f.flush()
            proc = subprocess.Popen(["aplay", "-q", f.name])
            self.playing = proc
            proc.wait()
            self.playing = None

    def _worker(self):
        while True:
            item = self.queue.get()
            try:
                if isinstance(item, bytes):
                    wav = item
                else:
                    t = time.time()
                    wav = self._synthesize(item)
                    print(f"Speech: {time.time() - t:.1f}s to synthesize {item[:60]!r}")
                self.speaking = True
                self._play(wav)
            except Exception as e:  # network down, server busy: keep the thread alive
                print("Speech failed:", e)
            finally:
                self.speaking = False
                self.queue.task_done()

    def wait(self):
        """Block until everything queued has been spoken."""
        self.queue.join()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Say a sentence through the TTS server")
    parser.add_argument("text")
    parser.add_argument("--server", default="http://192.168.50.154:8765")
    parser.add_argument("--voice", default=None)
    args = parser.parse_args()
    s = Speech(args.server, args.voice)
    print("server:", s.health())
    s.say(args.text)
    s.wait()
