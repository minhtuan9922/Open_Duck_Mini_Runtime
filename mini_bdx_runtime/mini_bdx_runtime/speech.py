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
import os
import queue
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from threading import Thread

VOICE_FILE = os.path.expanduser("~/.duck_voice.json")  # the voice picked on the page
MAX_QUEUE = 30  # a story comes in up to ~20 sentences; older requests are dropped rather than piling up (a reply comes in sentences)
CHECK_EVERY_S = 5  # how often to check that the voice server answers
ERROR_SHOW_S = 10  # how long a failed sentence is reported to the page


class Speech:
    def __init__(self, server_url, voice=None, timeout_s=30.0):
        self.server_url = server_url.rstrip("/")
        self.voice = voice
        self.timeout_s = timeout_s
        self.speaking = False  # True while audio is playing (e.g. to mute a mic)
        self.playing = None  # pygame channel or aplay process now playing
        self.queue = queue.Queue(maxsize=MAX_QUEUE)
        self.online = None  # None until the first check, then whether the server answers
        self.error = ""  # why the last sentence could not be spoken
        self.error_time = 0.0
        Thread(target=self._worker, daemon=True).start()
        Thread(target=self._watch, daemon=True).start()

    def recent_error(self):
        """The last speaking error, if it happened in the last few seconds."""
        return self.error if time.time() - self.error_time < ERROR_SHOW_S else ""

    def _watch(self):
        while True:
            self.online = self.health() is not None
            time.sleep(CHECK_EVERY_S)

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

    def restore_voice(self):
        """Use the voice picked on the page last time, if any, and tell the
        server (in the background: it may not be up yet)."""
        try:
            with open(VOICE_FILE) as f:
                voice = json.load(f).get("voice")
        except (OSError, ValueError):
            return
        if voice:
            self.voice = voice
            Thread(target=self._tell_server, args=(voice,), daemon=True).start()

    def set_voice(self, voice):
        """Speak with another of the server's voices from now on, the chat
        answers too. Raises OSError/ValueError if the server refuses it."""
        self._tell_server(voice, retries=1)
        self.voice = voice
        try:
            with open(VOICE_FILE, "w") as f:
                json.dump({"voice": voice}, f, ensure_ascii=False)
        except OSError as e:
            print("Speech: could not save the voice:", e)

    def _tell_server(self, voice, retries=20):
        for i in range(retries):
            try:
                req = urllib.request.Request(
                    self.server_url + "/voice",
                    data=json.dumps({"voice": voice}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                urllib.request.urlopen(req, timeout=5).close()
                return
            except urllib.error.HTTPError:
                raise ValueError(f"the server does not know the voice {voice!r}")
            except OSError:
                if i + 1 == retries:
                    raise
                time.sleep(15)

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
                self.online = True
                self.speaking = True
                self._play(wav)
            except Exception as e:  # network down, server busy: keep the thread alive
                print("Speech failed:", e)
                if isinstance(e, TimeoutError) or "timed out" in str(e):
                    self.error = "server giọng nói không trả lời kịp"
                elif isinstance(e, urllib.error.URLError) or isinstance(e, ConnectionError):
                    self.online = False
                    self.error = "không kết nối được server giọng nói"
                else:
                    self.error = str(e)[:120]
                self.error_time = time.time()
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
