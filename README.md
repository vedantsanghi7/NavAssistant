# Navigation Assistant

A real-time navigation assistant for visually impaired users. It uses a laptop webcam to detect obstacles, identify objects, find walkable paths, and speak out concise audio warnings so a blind person can navigate safely.

## What it does

- **Depth estimation** using MiDaS to detect how close things are
- **Object detection** using YOLOv8n to identify what's around (people, cars, chairs, dogs, etc.)
- **Walkable path detection** using depth gradients + LRASPP segmentation to find safe floor areas
- **Audio feedback** that speaks concise warnings like "Car, left, very close!" or "Person, on your right" with priority-based interruption (a car appearing close will cut off less urgent speech instantly)

## Models used

| Model | Purpose | Size |
|-------|---------|------|
| MiDaS v2.1 Small | Monocular depth estimation | ~30 MB |
| YOLOv8n | Object detection (COCO 80 classes) | ~6 MB |
| LRASPP MobileNetV3 | Semantic segmentation for floor detection | ~12 MB |

All weights download automatically on first run and get cached.

## Setup

```bash
cd navigation_assistant
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Running

```bash
# built-in webcam
python3 main.py

# see which camera devices are connected
python3 main.py --list-cameras

# a phone camera, as a network stream or as a camera device
python3 main.py --source http://192.168.1.42:8080/video --phone
python3 main.py --source 1 --phone

# test with a recorded file
python3 main.py --source path/to/video.mp4
```

Press `q` to quit.

| Flag | Purpose |
|------|---------|
| `--source` | Camera index, stream URL, or file path. Default: built-in webcam |
| `--list-cameras` | Probe camera indices and print the ones that work |
| `--phone` | Assume a 70° field of view instead of a webcam's 60° |
| `--hfov N` | Set the horizontal field of view explicitly, in degrees |
| `--rotate N` | Rotate frames 90/180/270° for a sideways-mounted phone |

## Using a phone as the camera

**→ [PHONE_CAMERA_SETUP.md](PHONE_CAMERA_SETUP.md)** walks through it step by
step: installing IP Webcam, which resolution to pick, holding the phone in
landscape, the wired USB alternative, and troubleshooting.

The short version — phone and Mac on the same WiFi, IP Webcam started on the
phone, then:

```bash
python3 main.py --source http://192.168.1.42:8080/video --phone
```

### Why `--phone` matters

Distances are computed with the pinhole model, `Z = f × H / h`, where `f` is the
focal length in pixels. A laptop webcam is around 60° horizontally; a phone's
main camera is nearer 70°. At 640px wide that is f=554 versus f=457 — so running
a phone without `--phone` shrinks every announced distance by about 20%, and the
app starts shouting "very close!" at things that are still metres away. Use
`--hfov` if you know your camera's real figure. Avoid a phone's ultrawide (0.5×)
lens; past ~100° the model degrades badly.

Frames are letterboxed to 640×480 with a single uniform scale factor regardless
of what the source sends, so a 1080p or portrait feed keeps its geometry and the
focal length is scaled to match.

## How the audio works

The audio system has 3 priority tiers:

1. **Critical** - imminent danger (obstacle <1m, vehicle close). Interrupts anything currently being spoken.
2. **Alert** - nearby hazards (object at 2m, path blocked). Interrupts scene info only.
3. **Info** - scene awareness (path clear, direction changes). Only plays during silence.

If a specific object is detected in a zone (like a person on the right), the system skips the generic zone warning and says the object instead since that's more useful. Messages are kept short so the user isn't overwhelmed.

On macOS it uses the native `say` command which can be killed mid-sentence for instant interruption. Falls back to pyttsx3 on other platforms.

## Project structure

```
main.py              - entry point, runs the main loop
config.py            - all tunable parameters and thresholds
camera_source.py     - unified webcam / phone / stream / file frame source
depth_estimator.py   - MiDaS depth estimation with EMA smoothing
zone_analyzer.py     - splits frame into left/center/right zones, classifies danger
object_detector.py   - YOLOv8n detection + distance estimation via pinhole camera model
path_detector.py     - walkable floor detection using depth gradients + segmentation
audio_feedback.py    - priority-based TTS with interruption support
visualization.py     - debug window with overlays
```

## Config

Everything is tunable in `config.py`. Some useful ones:

- `ENABLE_SEGMENTATION` - set to `False` for higher FPS if you don't need path detection
- `YOLO_CONFIDENCE` - detection threshold (default 0.40)
- `SPEECH_RATE` - how fast the TTS speaks (default 245 WPM)
- `COOLDOWN_CRITICAL` / `COOLDOWN_ALERT` / `COOLDOWN_INFO` - how often each tier can repeat

## Requirements

- Python 3.8+
- A camera: laptop webcam, phone (see above), or a test video
- Speakers/headphones
- macOS recommended (uses Metal GPU acceleration + native `say` for audio). Works on Linux/Windows too.
