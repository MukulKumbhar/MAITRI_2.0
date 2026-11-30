"""
MAITRI 2.0 — Shared Live State
Thread-safe container for passing results from the WebRTC video thread
to the Streamlit main thread.
"""

import threading
import time
from dataclasses import dataclass, field
from typing import Dict, Optional
import numpy as np


def _zero_emotion_probs() -> Dict[str, float]:
    """Return an all-zero 7-class emotion probability map for standby/no-signal states."""
    return {
        "angry": 0.0, "disgust": 0.0, "fear": 0.0,
        "happy": 0.0, "neutral": 0.0, "sad": 0.0, "surprise": 0.0,
    }


@dataclass
class LiveState:
    """
    Shared state between the VideoTransformer (WebRTC thread) and
    the Streamlit main thread.  All access must go through the lock.
    """
    lock: threading.Lock = field(default_factory=threading.Lock)
    face_lock: threading.Lock = field(default_factory=threading.Lock)
    voice_lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self):
        # Alias lock to face_lock for backward compatibility
        self.lock = self.face_lock

    # Face
    face_emotion:    str                    = "STANDBY"
    emotion_probs:   Dict[str, float]       = field(default_factory=_zero_emotion_probs)
    face_confidence: float                  = 0.0
    face_quality:    float                  = 0.0
    face_error:      Optional[str]          = None
    face_active:     bool                   = False
    camera_connected: bool                  = False
    _last_face_at:   float                  = 0.0

    # Eye
    ear:             float                  = 0.0
    blink_rate:      float                  = 0.0
    fatigue_label:   str                    = "STANDBY"
    fatigue_strain:  float                  = 0.0
    eye_quality:     float                  = 0.0
    eye_available:   bool                   = False

    # DIP & Video Quality Telemetry
    blur_score:      float                  = 0.0
    is_blurry:       bool                   = False
    dip_active:      bool                   = True

    # Persistent face bounding box (last detected — survives frames between DeepFace runs)
    face_box:        Optional[Dict[str, int]] = None

    # Voice
    voice_emotion:   str                    = "STANDBY"
    voice_probs:     Dict[str, float]       = field(default_factory=_zero_emotion_probs)
    voice_confidence: float                 = 0.0
    voice_quality:   float                  = 0.0
    is_speaking:     bool                   = False
    voice_available: bool                   = False
    voice_rms:       float                  = 0.0
    voice_active:    bool                   = False
    mic_connected:   bool                   = False
    _last_spoke_at:  float                  = 0.0

    # Frame counter (for throttling heavy models)
    frame_count:     int                    = 0
    _cached_face_snap: Optional[dict]       = None

    def snapshot_face_nonblocking(self) -> dict:
        """Non-blocking snapshot for 30 FPS video thread (zero lock wait)."""
        if self.face_lock.acquire(blocking=False):
            try:
                self._cached_face_snap = {
                    "face_emotion":     self.face_emotion,
                    "emotion_probs":    dict(self.emotion_probs),
                    "face_confidence":  self.face_confidence,
                    "face_quality":     self.face_quality,
                    "face_error":       self.face_error,
                    "face_active":      self.face_active,
                    "camera_connected": self.camera_connected,
                    "ear":              self.ear,
                    "blink_rate":       self.blink_rate,
                    "fatigue_label":    self.fatigue_label,
                    "fatigue_strain":   self.fatigue_strain,
                    "eye_quality":      self.eye_quality,
                    "eye_available":    self.eye_available,
                    "blur_score":       self.blur_score,
                    "is_blurry":        self.is_blurry,
                    "dip_active":       self.dip_active,
                    "face_box":         dict(self.face_box) if self.face_box else None,
                    "frame_count":      self.frame_count,
                }
            finally:
                self.face_lock.release()
        if self._cached_face_snap is not None:
            return dict(self._cached_face_snap)
        return self.snapshot_face()

    def snapshot_face(self) -> dict:
        """Return face, eye, and video telemetry under face_lock (<0.05ms)."""
        with self.face_lock:
            return {
                "face_emotion":     self.face_emotion,
                "emotion_probs":    dict(self.emotion_probs),
                "face_confidence":  self.face_confidence,
                "face_quality":     self.face_quality,
                "face_error":       self.face_error,
                "face_active":      self.face_active,
                "camera_connected": self.camera_connected,
                "ear":              self.ear,
                "blink_rate":       self.blink_rate,
                "fatigue_label":    self.fatigue_label,
                "fatigue_strain":   self.fatigue_strain,
                "eye_quality":      self.eye_quality,
                "eye_available":    self.eye_available,
                "blur_score":       self.blur_score,
                "is_blurry":        self.is_blurry,
                "dip_active":       self.dip_active,
                "face_box":         dict(self.face_box) if self.face_box else None,
                "frame_count":      self.frame_count,
            }

    def snapshot_voice(self) -> dict:
        """Return voice telemetry under voice_lock (<0.05ms)."""
        with self.voice_lock:
            return {
                "voice_emotion":    self.voice_emotion,
                "voice_probs":      dict(self.voice_probs),
                "voice_confidence": self.voice_confidence,
                "voice_quality":    self.voice_quality,
                "is_speaking":      self.is_speaking,
                "voice_available":  self.voice_available,
                "voice_rms":        self.voice_rms,
                "voice_active":     self.voice_active,
                "mic_connected":    self.mic_connected,
            }

    def decay_voice_if_silent(self, decay_after_sec: float = 3.0) -> None:
        """Reset voice emotion probabilities to zero after sustained silence."""
        now = time.monotonic()
        with self.voice_lock:
            if self.is_speaking:
                self._last_spoke_at = now
                return
            if self._last_spoke_at == 0.0 or (now - self._last_spoke_at) >= decay_after_sec:
                self.voice_probs = _zero_emotion_probs()
                self.voice_emotion = "STANDBY"
                self.voice_confidence = 0.0
                self.voice_quality = 0.0

    def clear_voice(self, disconnected: bool = False) -> None:
        """Immediately reset voice affect telemetry to standby/zeros."""
        with self.voice_lock:
            self.is_speaking = False
            self.voice_rms = 0.0
            self.voice_emotion = "STANDBY"
            self.voice_probs = _zero_emotion_probs()
            self.voice_confidence = 0.0
            self.voice_quality = 0.0
            self.voice_active = False
            if disconnected:
                self.mic_connected = False
                self.voice_available = False

    def clear_face(self, disconnected: bool = False) -> None:
        """Immediately clear face affect telemetry when no face or camera is off."""
        with self.face_lock:
            self.face_active = False
            self.face_emotion = "STANDBY" if disconnected else "NO_FACE"
            self.emotion_probs = _zero_emotion_probs()
            self.face_confidence = 0.0
            self.face_quality = 0.0
            self.face_box = None
            self.eye_available = False
            self.ear = 0.0
            self.blink_rate = 0.0
            self.fatigue_strain = 0.0
            self.fatigue_label = "STANDBY" if disconnected else "NO FACE"
            if disconnected:
                self.camera_connected = False
                self.blur_score = 0.0

    def snapshot(self) -> dict:
        """Return a plain dict copy of all telemetry — safe to read from main thread."""
        snap = self.snapshot_face()
        snap.update(self.snapshot_voice())
        return snap

