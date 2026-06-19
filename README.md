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
# live webcam
python3 main.py

# test with a video file
python3 main.py --video path/to/video.mp4
```

Press `q` to quit.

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
- Webcam (or a test video)
- Speakers/headphones
- macOS recommended (uses Metal GPU acceleration + native `say` for audio). Works on Linux/Windows too.
