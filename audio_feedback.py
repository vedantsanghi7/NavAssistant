"""
Audio Feedback Module — Redesigned for Blind Navigation (v2)

Architecture:
    Scene Data → update() → Smart Composer → PriorityQueue → SpeechScheduler → subprocess "say"
                                                                    ↑
                                                            InterruptController

v2 fixes:
- Zone-object deduplication: if a person is detected on the right, DON'T also
  say "Watch right" — "person, right" is strictly more informative.
- Anti-starvation: zone warnings can't endlessly block object announcements.
  After speaking a zone warning, object warnings get priority for the next slot.
- Round-robin fairness: alternates between categories to ensure everything
  important gets heard.
- Faster scheduler polling (25ms) for near-instant pickup.
"""

import subprocess
import threading
import time
import platform

from config import (
    PRIORITY_CRITICAL,
    PRIORITY_ALERT,
    PRIORITY_INFO,
    PRIORITY_ZONE_CLOSE,
    PRIORITY_ZONE_MEDIUM,
    PRIORITY_OBJECT_VERY_CLOSE,
    PRIORITY_OBJECT_NEARBY,
    PRIORITY_PATH,
    SPEECH_RATE,
    SPEECH_RATE_CRITICAL,
    SPEECH_VOICE,
    COOLDOWN_CRITICAL,
    COOLDOWN_ALERT,
    COOLDOWN_INFO,
    COOLDOWN_SAME_OBJECT,
    COOLDOWN_SECONDS,
    CATEGORY_COOLDOWNS,
    SCENE_BATCH_INTERVAL,
    MESSAGE_MAX_AGE,
    SAFE,
    DANGER_CLOSE,
    DANGER_MEDIUM,
    WARNING_MESSAGES,
    ZONE_SPEAK_NAMES,
    OBJECT_MSG_VERY_CLOSE,
    OBJECT_MSG_CLOSE,
    OBJECT_MSG_NEARBY,
    PATH_MESSAGES,
    CRITICAL_OBJECTS,
    DISTANCE_LABELS,
)


class AudioFeedback:
    """
    Priority-based audio feedback for blind navigation.

    Behaves like a sighted companion: immediately shouts on danger,
    uses concise language, never repeats uselessly, and ensures the
    user always knows WHAT is near them (not just "something is close").
    """

    def __init__(self):
        # ── Speech subprocess management ───────────────────────────
        self._process = None
        self._process_lock = threading.Lock()

        # ── Message queue ──────────────────────────────────────────
        # Each entry: (priority, timestamp, text, category, cooldown_key)
        self._queue = []
        self._queue_lock = threading.Lock()

        # ── Cooldown tracking ──────────────────────────────────────
        self._cooldowns = {}           # (category, key) → timestamp

        # ── State ──────────────────────────────────────────────────
        self._current_priority = None
        self._current_category = None
        self._speaking = False
        self._running = True
        self._last_path_direction = None
        self._last_scene_batch_time = 0.0
        self._last_spoke_zone = False  # Anti-starvation flag

        # ── Scene batch accumulator ────────────────────────────────
        self._scene_items = []
        self._scene_lock = threading.Lock()

        # ── Start scheduler daemon ─────────────────────────────────
        self._thread = threading.Thread(target=self._scheduler_loop, daemon=True)
        self._thread.start()

        # Platform check
        self._use_say = (platform.system() == "Darwin")
        if not self._use_say:
            print("[AudioFeedback] WARNING: Not macOS — falling back to pyttsx3")
            self._init_pyttsx3()

    def _init_pyttsx3(self):
        """Fallback TTS for non-macOS."""
        try:
            import pyttsx3
            self._pyttsx3_engine = pyttsx3.init()
            self._pyttsx3_engine.setProperty("rate", SPEECH_RATE)
        except Exception as e:
            print(f"[AudioFeedback] pyttsx3 fallback failed: {e}")
            self._pyttsx3_engine = None

    # ═══════════════════════════════════════════════════════════════
    #  PUBLIC API
    # ═══════════════════════════════════════════════════════════════

    def update(self, zone_results=None, detections=None, path_result=None):
        """
        Unified scene update — the SMART way to feed all data at once.

        Key intelligence: if we know WHAT object is in a zone, we skip
        the generic zone warning and use the object warning instead.
        "person, right, close!" > "Watch right"
        """
        # ── Step 1: Figure out which zones have identified objects ──
        zones_with_objects = set()
        if detections:
            for det in detections:
                if det["distance_category"] != "far":
                    zones_with_objects.add(det["zone"])

        # ── Step 2: Zone warnings — ONLY for zones without objects ─
        if zone_results:
            self._warn_zones_smart(zone_results, zones_with_objects)

        # ── Step 3: Object warnings — these are more informative ───
        if detections:
            self._warn_objects_smart(detections)

        # ── Step 4: Path guidance ──────────────────────────────────
        if path_result:
            self.guide_path(path_result)

        # ── Step 5: Scene batch flush ──────────────────────────────
        self._flush_scene_batch_if_ready()

    def warn_zones(self, zone_results):
        """Legacy API — calls smart version with no object zones."""
        self._warn_zones_smart(zone_results, set())

    def warn_objects(self, detections):
        """Legacy API — calls smart version."""
        self._warn_objects_smart(detections)

    # ═══════════════════════════════════════════════════════════════
    #  SMART COMPOSERS
    # ═══════════════════════════════════════════════════════════════

    def _warn_zones_smart(self, zone_results, zones_with_objects):
        """
        Submit zone warnings, but SKIP zones where we already have
        a specific object detection (to avoid redundant/less-useful speech).
        """
        for r in zone_results:
            danger = r["danger"]
            if danger == SAFE:
                continue

            zone_key = r["zone"]

            # If we know WHAT is there (object detected), skip the
            # generic zone warning — the object warning is more useful.
            if zone_key in zones_with_objects:
                continue

            zone_name = ZONE_SPEAK_NAMES.get(zone_key, zone_key)
            msg = WARNING_MESSAGES[danger].format(zone=zone_name)

            if danger == DANGER_CLOSE:
                priority = PRIORITY_CRITICAL
            else:
                priority = PRIORITY_ALERT

            self._submit(msg, priority, "zone", zone_key)

    def _warn_objects_smart(self, detections):
        """
        Announce detected objects with concise, distance-aware messages.
        Up to 3 objects announced. Vehicles always get elevated priority.
        """
        if not detections:
            return

        announced = 0
        scene_objects = []

        for det in detections:
            dist_cat = det["distance_category"]
            cls = det["class"]
            zone_lbl = det["zone_label"]
            cooldown_key = f"{cls}_{det['zone']}"

            if dist_cat == "far":
                continue

            if dist_cat == "very_close":
                msg = OBJECT_MSG_VERY_CLOSE.format(cls=cls, zone=zone_lbl)
                # Everything very close is critical
                # Vehicles get extra urgency via faster speech (handled in _speak)
                self._submit(msg, PRIORITY_CRITICAL, "object", cooldown_key)
                announced += 1

            elif dist_cat == "close" and announced < 3:
                dist_label = det["distance_label"]
                msg = OBJECT_MSG_CLOSE.format(cls=cls, zone=zone_lbl, dist=dist_label)
                # Vehicles close = CRITICAL, others = ALERT
                if cls in CRITICAL_OBJECTS:
                    self._submit(msg, PRIORITY_CRITICAL, "object", cooldown_key)
                else:
                    self._submit(msg, PRIORITY_ALERT, "object", cooldown_key)
                announced += 1

            elif dist_cat == "nearby" and announced < 3:
                msg = OBJECT_MSG_NEARBY.format(cls=cls, zone=zone_lbl)
                if cls in CRITICAL_OBJECTS:
                    self._submit(msg, PRIORITY_ALERT, "object", cooldown_key)
                    announced += 1
                else:
                    # Non-urgent nearby → scene batch
                    scene_objects.append(msg)

        # Add non-urgent nearby objects to scene batch
        if scene_objects:
            with self._scene_lock:
                self._scene_items.extend(scene_objects[:3])

    def guide_path(self, path_result):
        """Submit path guidance. Only fires on direction changes."""
        if path_result is None:
            return

        direction = path_result["direction"]
        if direction == self._last_path_direction:
            return
        self._last_path_direction = direction

        msg = PATH_MESSAGES.get(direction, "")
        if not msg:
            return

        if direction == "blocked":
            self._submit(msg, PRIORITY_ALERT, "path", "direction")
        else:
            self._submit(msg, PRIORITY_INFO, "path", "direction")

    def shutdown(self):
        """Stop scheduler and kill speech."""
        self._running = False
        self._kill_current_speech()

    # ═══════════════════════════════════════════════════════════════
    #  MESSAGE QUEUE
    # ═══════════════════════════════════════════════════════════════

    def _submit(self, text, priority, category, cooldown_key=None):
        """
        Submit a message. Checks cooldown, deduplicates,
        and triggers interrupt if outranking current speech.
        """
        now = time.time()

        # ── Cooldown check ─────────────────────────────────────────
        key = (category, cooldown_key or text)
        cooldown = CATEGORY_COOLDOWNS.get(category, COOLDOWN_SECONDS)
        last = self._cooldowns.get(key, 0.0)
        if now - last < cooldown:
            return

        self._cooldowns[key] = now

        # ── Deduplicate: don't add if same text already in queue ───
        with self._queue_lock:
            for existing in self._queue:
                if existing[2] == text:
                    return  # Already queued
            self._queue.append((priority, now, text, category, cooldown_key))
            self._queue.sort(key=lambda x: (x[0], x[1]))

        # ── Check for interrupt ────────────────────────────────────
        self._check_interrupt(priority)

    def _check_interrupt(self, new_priority):
        """
        Interrupt rules:
            CRITICAL interrupts ALERT and INFO
            ALERT interrupts INFO only
            Same tier: let current finish (short messages)
        """
        if not self._speaking or self._current_priority is None:
            return

        if new_priority < self._current_priority:
            self._kill_current_speech()

    def _kill_current_speech(self):
        """Kill `say` subprocess instantly (~50ms)."""
        with self._process_lock:
            if self._process and self._process.poll() is None:
                try:
                    self._process.kill()
                    self._process.wait(timeout=0.1)
                except Exception:
                    pass
                self._process = None
            self._speaking = False
            self._current_priority = None
            self._current_category = None

    # ═══════════════════════════════════════════════════════════════
    #  SCENE BATCHING
    # ═══════════════════════════════════════════════════════════════

    def _flush_scene_batch_if_ready(self):
        """Compose batched scene summary from accumulated INFO items."""
        now = time.time()
        if now - self._last_scene_batch_time < SCENE_BATCH_INTERVAL:
            return

        with self._scene_lock:
            if not self._scene_items:
                return
            unique_items = list(dict.fromkeys(self._scene_items))[:4]
            self._scene_items.clear()

        if unique_items:
            batch_msg = ", ".join(unique_items)
            self._last_scene_batch_time = now
            self._submit(batch_msg, PRIORITY_INFO, "info", "scene_batch")

    # ═══════════════════════════════════════════════════════════════
    #  SPEECH SCHEDULER (Background Thread)
    # ═══════════════════════════════════════════════════════════════

    def _scheduler_loop(self):
        """
        Background daemon: pulls highest-priority message and speaks it.
        Implements anti-starvation: after speaking a zone warning,
        object/path messages get next-turn priority.
        """
        while self._running:
            message = self._dequeue_next()

            if message:
                priority, text, category = message
                self._speak(text, priority)
                # Track last category for anti-starvation
                self._last_spoke_zone = (category == "zone")
            else:
                time.sleep(0.025)  # 25ms polling — near-instant pickup

        self._kill_current_speech()

    def _dequeue_next(self):
        """
        Pull next message with anti-starvation logic.

        If we just spoke a zone warning, prefer an object/path message
        next (even if another zone warning has higher priority).
        This prevents zone warnings from endlessly blocking object
        announcements — the core cause of "person on right" being late.
        """
        now = time.time()

        with self._queue_lock:
            # Expire stale messages
            self._queue = [
                e for e in self._queue
                if now - e[1] < MESSAGE_MAX_AGE
            ]

            if not self._queue:
                return None

            # Anti-starvation: if we just spoke a zone warning,
            # look for a non-zone message first
            if self._last_spoke_zone:
                for i, entry in enumerate(self._queue):
                    if entry[3] != "zone":  # category != zone
                        picked = self._queue.pop(i)
                        return (picked[0], picked[2], picked[3])

            # Default: take highest priority (first in sorted queue)
            entry = self._queue.pop(0)
            return (entry[0], entry[2], entry[3])

    def _speak(self, text, priority):
        """Speak text via macOS `say` or pyttsx3 fallback."""
        self._speaking = True
        self._current_priority = priority

        try:
            if self._use_say:
                self._speak_say(text, priority)
            else:
                self._speak_pyttsx3(text)
        except Exception as e:
            print(f"[AudioFeedback] Speech error: {e}")
        finally:
            self._speaking = False
            self._current_priority = None
            self._current_category = None

    def _speak_say(self, text, priority):
        """Speak using macOS `say` — non-blocking, killable."""
        rate = str(SPEECH_RATE_CRITICAL if priority == PRIORITY_CRITICAL else SPEECH_RATE)
        cmd = ["say", "-r", rate]
        if SPEECH_VOICE:
            cmd.extend(["-v", SPEECH_VOICE])
        cmd.append(text)

        with self._process_lock:
            if not self._running:
                return
            try:
                self._process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except FileNotFoundError:
                print("[AudioFeedback] `say` not found — macOS only")
                return

        try:
            self._process.wait()
        except Exception:
            pass

    def _speak_pyttsx3(self, text):
        """Fallback: pyttsx3 (blocking, no interrupt)."""
        if not hasattr(self, '_pyttsx3_engine') or self._pyttsx3_engine is None:
            return
        try:
            self._pyttsx3_engine.say(text)
            self._pyttsx3_engine.runAndWait()
        except Exception as e:
            print(f"[AudioFeedback] pyttsx3 error: {e}")
