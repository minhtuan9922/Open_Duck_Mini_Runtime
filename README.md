# Open Duck Mini Runtime

## Simplified install via pre-built Duck image

As an alternative to setting up everything manually, there is a ready-to-flash system image for the Open Duck Mini platform. It is tested to work on Open Duck hardware built to the standard specs.

**Download:** [latest image release](https://github.com/maxmakesstuff/Open_Duck_Mini_Runtime/releases) (hosted in the fork of MaxMakesStuff, who builds and maintains the image, so new versions show up there first).

Good to know before you flash: The image does not contain the plain code of this repository. It runs "OpenDuck Supercharged", a community fork of this runtime that adds a phone web interface, a guided first-time setup and a couple of stability and animation features on top. The walk policy and the hardware are the same as described here. If you want the unmodified runtime, follow the manual setup below instead.

The image includes all essential runtime dependencies, autostart scripts, and environment configurations pre-installed. It is optimized for first-boot setup, so walking, puppet, and control modules work after you ran the first-time setup for your Duck. This image is currently only tested on the Raspberry Pi Zero 2W and based on Raspberry Pi OS Lite (64-Bit). If you run into issues with the pre-built image or have any feedback, please message MaxMakesStuff on the Discord community.

Please follow the instructions in [docs/INSTALL.md](docs/INSTALL.md) closely to use this image file. There is also a full YouTube tutorial on how to install the image, it is log 13 of the build guide: [Build an Open Duck Mini V2](https://youtube.com/playlist?list=PLZ1Ckbx73hIs). If you wish to compile and publish your own release, you can learn how to do so by following [docs/RELEASE_GUIDE.md](docs/RELEASE_GUIDE.md).

Follow below steps only if you wish to start from scratch:

## Raspberry Pi zero 2W setup

### Install Raspberry Pi OS

Download Raspberry Pi OS Lite (64-bit) from here : https://www.raspberrypi.com/software/operating-systems/

Follow the instructions here to install the OS on the SD card : https://www.raspberrypi.com/documentation/computers/getting-started.html

With the Raspberry Pi Imager, you can pre-configure session, wifi and ssh. Do it like below :

![imager_setup](https://github.com/user-attachments/assets/7a4987b2-de83-41dd-ab7f-585259685f16)

> Tip: I configure the rasp to connect to my phone's hotspot, this way I can connect to it from anywhere.

### Setup SSH (If not setup during the installation)

When first booting on the rasp, you will need to connect a screen and a keyboard. The first thing you should do is connect to a wifi network and enable SSH.

To do so, you can follow this guide : https://www.raspberrypi.com/documentation/computers/configuration.html#setting-up-wifi

Then, you can connect to your rasp using SSH without having to plug a screen and a keyboard.

### Update the system and install necessary stuff

```bash
sudo apt update
sudo apt upgrade
sudo apt install git
sudo apt install python3-pip
sudo apt install python3-virtualenvwrapper
(optional) sudo apt install python3-picamzero

```

Add this to the end of the `.bashrc`:

```bash
export WORKON_HOME=$HOME/.virtualenvs
export PROJECT_HOME=$HOME/Devel
source /usr/share/virtualenvwrapper/virtualenvwrapper.sh
```

### Enable I2C

`sudo raspi-config` -> `Interface Options` -> `I2C`

TODO set 400KHz ?

### Set the usbserial latency timer

> Only needed if your motor control board uses an FTDI chip (`ftdi_sio` driver, shows up as `/dev/ttyUSB*`). Boards with a CH343 chip (`lsusb` shows `1a86:55d3`) use the `cdc_acm` driver and show up as `/dev/ttyACM0`, which has no latency timer: skip this step for them.

```bash
cd  /etc/udev/rules.d/
sudo touch 99-usb-serial.rules
sudo nano 99-usb-serial.rules
# copy the following line in the file
SUBSYSTEM=="usb-serial", DRIVER=="ftdi_sio", ATTR{latency_timer}="1"
```

### Set the udev rules for the motor control board

TODO


### Setup xbox one controller over bluetooth

Turn your xbox one controller on and set it in pairing mode by long pressing the sync button on the top of the controller.

Run the following commands on the rasp :

```bash
bluetoothctl
scan on
```

Wait for the controller to appear in the list, then run :

```bash
pair <controller_mac_address>
trust <controller_mac_address>
connect <controller_mac_address>
```

The led on the controller should stop blinking and stay on.

You can test that it's working by running

```bash
python3 mini_bdx_runtime/mini_bdx_runtime/xbox_controller.py
```

## Speaker wiring and configuration
Follow this tutorial

> For now, don't activate `/dev/zero` when they ask

https://learn.adafruit.com/adafruit-max98357-i2s-class-d-mono-amp?view=all


## Install the runtime

### Make a virtual environment and activate it

```bash
mkvirtualenv -p python3 open-duck-mini-runtime
workon open-duck-mini-runtime
```

Clone this repository on your rasp, cd into the repo, then :

```bash
git clone https://github.com/apirrone/Open_Duck_Mini_Runtime
cd Open_Duck_Mini_Runtime
git checkout v2
pip install -e .
```

> On Raspberry Pi OS trixie (Python 3.13), `setup.cfg` accepts newer numpy, onnxruntime and pygame than the original pins, since those have no Python 3.13 wheels. If an older install fails with `The platform library 'gpiod' was not found`, run `pip install "gpiod>=2.2.2,<3"`.

> Run the scripts from the `scripts/` directory (or anywhere outside the repo root). From the repo root, the `mini_bdx_runtime/` folder shadows the installed package and imports fail with `ModuleNotFoundError: No module named 'mini_bdx_runtime.xxx'`.

In Raspberry Pi 5, you need to perform the following operations

```bash
pip uninstall -y RPi.GPIO
pip install lgpio
```


## Test the IMU

```bash
python3 mini_bdx_runtime/mini_bdx_runtime/raw_imu.py
```

You can also run `python3 scripts/imu_server.py` on the robot and `python3 scripts/imu_client.py --ip <robot_ip>` on your computer to check that the frame is oriented correctly. 

> To find the ip address of the robot, run `ifconfig` on the robot

## Test motors

This will allow you to verify all your motors are connected and configured.

```bash
python3 scripts/check_motors.py
```

## Make your duck_config.json

Copy `example_config.json` in the home directory of your duck and rename it `duck_config.json`.

`cp example_config.json ~/duck_config.json`

In this file, you can configure some stuff, like registering if you installed the expression features, installed the imu upside down or and other stuff. You also write the joints offsets of your duck here

## Find the joints offsets

This script will guide you through finding the joints offsets of your robot that you can then write in your `duck_config.json`

> This procedure won't be necessary in the future as we will be flashing the offsets directly in each motor's eeprom.

```bash
cd scripts/
python find_soft_offsets.py
```

## Run the walk !

Download the [latest policy checkpoint ](https://github.com/apirrone/Open_Duck_Mini/blob/v2/BEST_WALK_ONNX_2.onnx) and copy it to your duck.

`cd scripts/`

`python v2_rl_walk_mujoco.py --onnx_model_path <path_to>/BEST_WALK_ONNX_2.onnx`



```
- The commands are : 
- A to pause/unpause
- X to turn on/off the projector
- B to play a random sound
- Y to turn on/off head control (very experimental, I don't recommend trying that, it can break your duck's head)
- left and right triggers to control the left and right antennas
- LB (new!) press and hold to increase the walking frequency, kind of a sprint mode 🙂
```

### No xbox controller ? Use the keyboard

Run the walk from an SSH terminal with `--controller keyboard` :

`python v2_rl_walk_mujoco.py --onnx_model_path <path_to>/BEST_WALK_ONNX_2.onnx --controller keyboard`

A terminal can't tell when a key is released, so each press adds one step of speed, which is kept until you change it. Press `SPACE` to stop moving.

```
- w / s : forward / backward          - a / d : strafe left / right
- q / e : turn left / right           - SPACE : stop moving
- p     : pause / unpause (A)         - r     : toggle sprint (LB)
- + / - : phase frequency offset      - x     : projector, b : random sound
- [ / ] : left / right antenna        - h     : help, Ctrl+C : quit
```

You can test the keys without the robot moving with `python3 mini_bdx_runtime/mini_bdx_runtime/keyboard_controller.py`.

### Or use your phone's browser

`python v2_rl_walk_mujoco.py --onnx_model_path <path_to>/BEST_WALK_ONNX_2.onnx --controller web`

The script prints an address like `http://192.168.1.42:8080`: open it on a phone (or computer) on the same network as the duck. The page has a move joystick, a turn slider, pause / sprint / sound / light / frequency buttons and antenna sliders. Change the port with `--web_port`.

If the page stops talking to the duck for 0.5 s (phone locked, wifi lost, tab closed), the duck stops moving.

> There is no password : anyone who can reach the duck on the network can drive it. Use it on a network you trust, like your phone's hotspot.

You can try the page without the robot moving with `python3 mini_bdx_runtime/mini_bdx_runtime/web_controller.py`.

### No controller

Use `--controller none` to run the walk with no controller at all (the duck walks in place, there is no pause button).

## Talk to the duck (optional)

The duck can listen, answer out loud in Vietnamese and act on what you say ("đi tới hai giây", "gật đầu", "bật đèn"…). The Pi Zero 2W is too small for speech models, so a computer on the same network runs `scripts/voice_server.py` (or see [Qwen](#talk-to-the-duck-with-qwen-no-computer) below to do without the computer):

```
robot mic -> Whisper (speech to text) -> chat model (reply + robot actions) -> VieNeu-TTS -> robot speaker
```

### On the computer

CPU only is fine (tested on a 4-core i3, no GPU).

```bash
uv venv ~/.virtualenvs/vieneu --python 3.11
VIRTUAL_ENV=~/.virtualenvs/vieneu uv pip install vieneu faster-whisper openai
cd scripts
~/.virtualenvs/vieneu/bin/python voice_server.py --claude haiku
```

- `--claude haiku` answers with Claude through the logged-in [Claude Code](https://claude.com/claude-code) CLI (`claude` must be installed and logged in on this computer; no API key needed).
- If Claude does not answer, at startup or later, the server starts a local backup: `llama-server` from [llama.cpp](https://github.com/ggml-org/llama.cpp) with a Qwen 2.5 3B GGUF model. Set their paths with `--llama-server` and `--llama-model` (defaults: `~/llama.cpp/llama-b13132/llama-server` and `~/models/qwen2.5-3b-instruct-q4_k_m.gguf`). If either file is missing, there is no backup.
- Or use OpenAI instead: `OPENAI_API_KEY=... voice_server.py --model <model>`. The key stays on the computer, the robot never sees it.
- Ports: 8765 (HTTP) and 8766 (the robot's always-on mic for "Vịt ơi"). `--voice` sets the default voice, `--whisper` the Whisper model size.

Long answers are split into sentences: the duck starts speaking the first one while the next ones are still being made.

> There is no authentication: only run the server on a network you trust.

### On the robot

Add the server address to `duck_config.json`, then run the walk with `--controller web`:

```json
"voice_server_url": "http://<computer ip>:8765",
"tts_voice": null
```

`tts_voice` is the starting voice (`null`: the server's default). The robot records with the mic `plughw:CARD=sndrpigooglevoi` (`MIC_DEVICE` in `voice_chat.py`).

### On the web page

| Control | What it does |
|---|---|
| **Hỏi** (Enter) | ask the duck the typed text; it answers and does what was asked |
| **Nói** | the duck reads the typed text out loud |
| **🎤 Giữ để nói** (hold V) | talk while holding, the duck answers when you let go |
| **👂 Gọi tên** | always listening: say "Vịt ơi", then your request |
| **⏹ Ngắt** (Esc) or say "dừng lại" | stop talking (the rest of the answer is dropped) and stop moving |
| **🗣 voice menu** | pick the duck's voice, grouped by gender with region and style (⭐ recommended); remembered on both sides after a restart |
| **?** (next to the connection status) | help: every key and button, and the voice commands |

Without the voice server (computer off, server stopped, network down), the duck still walks and the page still drives it: only the talk controls stop working. The page checks the server every 5 s, greys them out with a message while it is away and turns them back on by itself when it returns. A sentence that could not be spoken is reported on the page.

### What you can ask

| Say | The duck |
|---|---|
| "đi tới hai giây", "lùi lại", "bước sang trái", "xoay phải" | walks or turns, 1 to 5 s (2 s if no time is said) |
| "đi tới ba bước", "lùi hai bước" | walks that many steps (1 to 20), then stops |
| "nhìn lên", "nhìn trái" | looks that way for a moment, then straight again |
| "gật đầu", "lắc đầu", "nghiêng đầu", "vẫy ăng-ten" | the gesture; add a time ("gật đầu 10 giây", up to 30 s) to make it last |
| "nhảy đi", "nhún nhảy" | dances on the spot: head to the beat and antennas, the legs stay still (8 s, or the time said, up to 30 s) |
| "nháy mắt", "nhắm mắt", "bật đèn", "kêu đi" | eyes, head light, sounds |
| "pin còn bao nhiêu" | says the battery level |
| "kể chuyện", "hát một bài" | tells a short story, or recites a rhymed song it makes up about itself, dancing along |
| "dừng lại" | stops talking and moving |

Steps are counted for real: the walk loop counts each half gait period (one foot landing, about 4.3 steps a second at voice speed) and stops on the last one, with a time limit as a safety net. Walking is always slow (voice moves use 80 % of the stick range).

With the computer server, the answers may contain VieNeu sound cues (`[cười]`, `[thở dài]`, `[hắng giọng]`): the duck laughs, sighs or clears its throat. The page shows the text without them.

## Talk to the duck with Qwen (no computer)

Instead of the computer server, the robot can talk to Qwen-Omni-Realtime (`qwen3.8-omni-flash-realtime`, Alibaba Cloud Model Studio, Singapore region) directly: the Pi streams the mic to the model and plays its spoken answer, the model calls the same robot actions as tools. Only Internet access is needed.

1. In Model Studio (international site), create an API key and note your workspace ID (Workspace ID on the workspace page; it is not the model name).
2. Give them to the robot, either in its environment (`~/.bashrc`):

   ```bash
   export DASHSCOPE_API_KEY=...
   export DASHSCOPE_WORKSPACE_ID=...
   ```

   or in `~/.dashscope.env` (same two `KEY=value` lines, `chmod 600 ~/.dashscope.env`). Never commit them.
3. Run the walk with Qwen:

   ```bash
   python v2_rl_walk_mujoco.py --onnx_model_path <model.onnx> --controller web --voice_chat qwen
   ```

   When started over ssh, use `bash -ic "..."` so `~/.bashrc` is read. `"qwen_voice": "Tina"` in `duck_config.json` picks the voice.

Differences from the computer server:

- **🎤 Giữ để nói** works the same. **👂 Gọi tên** listens all the time without a wake word: Qwen hears when you stop talking and answers (no "Vịt ơi" needed).
- **Hỏi** (typed questions) does not work: the service refuses typed text. Typing "dừng lại" still stops the duck.
- One voice for everything (Qwen's), no VieNeu voice menu or sound cues.
- Its transcript (shown on the page and in the log) is made by a separate model and is sometimes in the wrong language; the answer is made from the audio itself. The duck is told to ask again rather than move when it did not hear clearly.
- A session lasts at most 120 minutes; the robot reconnects by itself.

`scripts/qwen_realtime_chat.py` is a standalone version for testing the mic, speaker and account without the walk (`--voice`, `--gain`, `--verbose`; `--barge-in` lets you interrupt it).

## Battery

When the duck has been standing still for 2 s, it reads the battery voltage from servos 12, 22 and 31 (every 30 s; the voltage sags while walking). The page shows it next to the connection status, as volts and an estimated percentage for a 2S 18650 pack.

- Below 7.0 V (twice in a row) the duck is "hungry": it says "Vịt đang đói, hãy cho Vịt ăn!", the battery turns red on the page and walking is disabled until the battery is back above 7.4 V. Head, sounds and lights still work.
- Ask "pin còn bao nhiêu" (by voice or typed with **Hỏi**) to hear the level.
