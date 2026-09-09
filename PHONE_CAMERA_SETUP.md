# Using a Phone as the Camera

A phone camera is much better than a laptop webcam for this app — better optics,
and you can actually point it where you're walking instead of where the lid
happens to face.

There are two ways to get the feed into the Mac. **Start with the wireless
route**; it needs nothing installed on the computer.

---

## Before you start

- **Both devices on the same WiFi network.** The Mac reaches the phone by its
  address on the local network. If the phone is on mobile data, or on a
  different network (a `_5GHz` band that's actually a separate network, or a
  guest network), the Mac cannot see it.
- **Hold the phone in landscape** (sideways, the long edge horizontal). This is
  explained below — it matters more than it sounds like it does.
- **Headphones or speakers on the Mac.** The spoken warnings come out of the
  laptop, not the phone.
- **Keep the phone screen on** while streaming. Android suspends the camera
  server when the screen locks. IP Webcam has an option to prevent this.

### Why landscape

The pipeline works on a 4:3 frame, 640×480. Whatever the phone sends is scaled
to fit inside that box without distorting it, and any leftover margin is filled
with black.

- **Landscape 4:3** (e.g. 960×720) → fills the frame exactly. No waste.
- **Landscape 16:9** (e.g. 1280×720) → thin black bars top and bottom.
- **Portrait** (e.g. 720×960) → large black bars left and right. You lose roughly
  40% of the usable frame, and the obstacle detector ends up analysing black
  padding instead of floor.

So: landscape, and pick a 4:3 resolution if the app offers one.

---

## Wireless setup (recommended)

### 1. Install the app on the phone

**Android** — install [IP Webcam](https://play.google.com/store/apps/details?id=com.pas.webcam)
(free, by Pavel Khlebovich).

**iPhone** — any app that serves an MJPEG or RTSP stream works the same way.
An iPhone can also connect as a plain camera device via Continuity Camera; see
the second half of this document.

### 2. Configure it

Open IP Webcam. You land on a long settings list — **don't tap Start yet**.

| Setting | Where | Value |
|---------|-------|-------|
| Video resolution | Video preferences → Video resolution | `960x720` if available, else `640x480`, else `1280x720` |
| Quality | Video preferences → Quality | around `50` |
| Orientation | Video preferences → Video orientation | `Landscape` |

Do not use 1920×1080. Those pixels get scaled down to 640×480 anyway, so all
they cost you is WiFi bandwidth and CPU spent decoding frames you throw away —
which shows up as lag. On a navigation aid, lag means the warning describes
where you *were*.

### 3. Start the server

Scroll to the very bottom of the settings list → **Start server**.

The phone displays a URL at the bottom of the screen, like:

```
http://192.168.1.42:8080
```

Note that address. It changes when you join a different network.

### 4. Run it on the Mac

```bash
cd /Users/vedantsanghi/Documents/KXRTask/navigation_assistant
```

```bash
./venv/bin/python main.py --source http://192.168.1.42:8080/video --phone
```

Replace `192.168.1.42:8080` with the address your phone showed. Keep `/video`
on the end — that is the MJPEG endpoint, not part of the address.

That's it. No installation on the Mac, and no camera permission needed — reading
an HTTP stream bypasses the macOS camera gate entirely.

---

## What a successful start looks like

```
[Main] Opening source: http://192.168.1.42:8080/video
[Main] Waiting for first frame...
[Main] Source ready — stream http://192.168.1.42:8080/video (960x720)
[Main] Field of view 70° → focal length 457px at 640x480
[Main] Initialising depth estimator (MiDaS)...
```

**Check the resolution in parentheses matches what you set on the phone.** That
is your proof the stream is really connected and not silently falling back to
something else.

Models then load — roughly 25 seconds, MiDaS is the slow one. The debug window
opens and the app starts speaking.

Press **`q`** in the debug window to quit.

---

## Command reference

```bash
# built-in webcam
./venv/bin/python main.py

# phone over WiFi
./venv/bin/python main.py --source http://192.168.1.42:8080/video --phone

# phone over USB (see below)
./venv/bin/python main.py --source http://127.0.0.1:8080/video --phone

# phone mounted sideways
./venv/bin/python main.py --source http://192.168.1.42:8080/video --phone --rotate 90

# see which camera devices are connected
./venv/bin/python main.py --list-cameras

# recorded video file
./venv/bin/python main.py --source test.mp4
```

| Flag | What it does |
|------|--------------|
| `--source` | Camera index, stream URL, or file path |
| `--phone` | Assume a 70° field of view instead of a webcam's 60° |
| `--hfov N` | Set the field of view explicitly, if you know your camera's |
| `--rotate N` | Rotate frames 90/180/270° clockwise |
| `--list-cameras` | Probe camera indices and print which ones work |

### Always pass `--phone`

Distance is computed from how tall an object appears: `distance = focal × real_height / pixel_height`.
The focal length depends on the camera's field of view — about 60° for a laptop
webcam, about 70° for a phone's main camera.

Get it wrong and every distance is wrong by the same ratio. Running a phone
without `--phone` gives f=554 where it should be 457, shrinking every announced
distance by roughly 20% — the app starts shouting "very close!" at things still
metres away.

Use `--hfov` if you know your phone's actual figure. Avoid the ultrawide (0.5×)
lens; past about 100° the model breaks down.

---

## Wired setup (lower latency)

Worth doing if the wireless feed lags, or on a busy shared network. The video
goes over the USB cable instead of WiFi.

### 1. Enable USB debugging on the phone

- **Settings → About phone → tap "Build number" seven times**
- Then **Settings → System → Developer options → USB debugging** → on

### 2. Install adb on the Mac

```bash
brew install --cask android-platform-tools
```

### 3. Plug the phone in

Accept the "Allow USB debugging?" prompt on the phone. Verify the Mac sees it:

```bash
adb devices
```

You should see your device listed as `device` (not `unauthorized`).

### 4. Forward the port through the cable

```bash
adb forward tcp:8080 tcp:8080
```

### 5. Run against localhost

IP Webcam still has to be running on the phone. Then:

```bash
./venv/bin/python main.py --source http://127.0.0.1:8080/video --phone
```

The forward has to be re-run after unplugging the phone.

---

## Using the phone as a camera device instead

An **iPhone** offers Continuity Camera natively — it appears as a normal camera
as long as it is awake, unlocked and near the Mac. For **Android**, a
virtual-camera app such as [Iriun](https://iriun.com) or Camo installs a macOS
driver that does the same thing.

Find the index, then use it:

```bash
./venv/bin/python main.py --list-cameras
```

```bash
./venv/bin/python main.py --source 1 --phone
```

This route needs camera access granted to your terminal under **System Settings
→ Privacy & Security → Camera**. Without it every index fails with `not
authorized to capture video`. That permission requirement, plus the system
extension the Android apps install, is why the stream route is the easier
starting point.

---

## Troubleshooting

**`could not open url`**

- Is IP Webcam actually started on the phone? Reading the address off the
  settings screen isn't enough — you have to tap **Start server**.
- Try `/videofeed` instead of `/video`; some builds use that name.
- Check the phone is reachable at all:
  ```bash
  ping -c 3 192.168.1.42
  ```
  No reply means the two devices aren't on the same network, or the network
  blocks device-to-device traffic (common on university, office and public
  WiFi — it's called client isolation). If that's the cause, wireless will never
  work on that network and you need the USB route.
- Confirm the port is open:
  ```bash
  nc -z -G 5 192.168.1.42 8080
  ```

**Address stopped working** — phone IPs change when you rejoin a network or the
DHCP lease expires. Re-read it off the IP Webcam screen.

**Opened but produced no frames within 10s** — the address is right and the port
is open, but no video is arriving. Usually the phone screen locked and suspended
the camera, or another app grabbed it.

**Picture is sideways** — set orientation in IP Webcam, or add `--rotate 90`
(or `--rotate 270` if it goes the wrong way).

**Black bars around the picture** — the source isn't 4:3. Change the resolution
on the phone, and check you're holding it in landscape.

**Distances sound wrong** — you probably forgot `--phone`. If they're still off,
measure against something of known height and adjust with `--hfov`.

**`[PERF WARNING] FPS is 3.9`** on startup is normal — it measures the first
frame while the models are still warming up. Only act if the steady-state
`Frame N | FPS:` lines stay below 10. If they do, set
`ENABLE_SEGMENTATION = False` in `config.py` — that's the expensive stage.

**`Lost <url> — retrying`** — a WiFi dropout. It reconnects on its own and only
gives up after 60 seconds with no frames, so brief interruptions just pause the
feed rather than ending the session.
