"""Natural breathing and subtle cough audio processor for Anu (V Company).

Sarvam Bulbul v4-flash does not support breath or cough SSML tags, so this
processor inspects Anu's 24 kHz TTS PCM output in 10 ms blocks and adds subtle,
vocal-tract-shaped inhale breaths and an occasional gentle off-mic throat clear
or soft cough at natural clause boundaries while she speaks, without adding
distortion, static hiss, or dramatic pauses.
"""

from __future__ import annotations

import os
import random

import numpy as np

from pipecat.frames.frames import (
    Frame,
    InterruptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

_BLOCK_S = 0.01
_SILENCE_DBFS = -45.0
_SPEECH_CALIBRATION_FLOOR_DBFS = -32.0
_MIN_BREATH_PAUSE_S = 0.24
_MIN_COUGH_PAUSE_S = 0.12
_LEAD_S = 0.045
_PRE_PAD_S = 0.04
_SPEECH_BETWEEN_BREATHS_S = 2.0
_MID_BREATH_UNDER_DB = 23.0
_PRE_BREATH_UNDER_DB = 25.0
_COUGH_UNDER_DB = 13.5
_DEFAULT_SPEECH_DBFS = -21.0
_CACHE: dict[tuple[str, int], list[np.ndarray]] = {}


def human_sounds_enabled() -> bool:
    """Return whether organic breath and cough audio injection is enabled."""
    return os.environ.get("ANU_HUMAN_SOUNDS", "on").strip().lower() not in (
        "0",
        "off",
        "false",
    )


def _env_prob(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(0.0, min(1.0, float(raw)))
    except ValueError:
        return default


def breath_chance() -> float:
    """Probability that an eligible breath pause gets a subtle inhale."""
    return _env_prob("ANU_BREATH_CHANCE", 0.75)


def cough_chance() -> float:
    """Probability that Anu makes one subtle throat-clear/cough in a call."""
    return _env_prob("ANU_COUGH_CHANCE", 0.85)


def _smooth_turbulence_envelope(n: int, rate: int, rng: np.random.Generator) -> np.ndarray:
    """Generate slow organic aerodynamic micro-flutter (8-18 Hz) around 1.0."""
    raw = rng.standard_normal(n)
    freqs = np.fft.rfftfreq(n, 1 / rate)
    cutoff = rng.uniform(10.0, 18.0)
    lp = 1.0 / (1.0 + (freqs / cutoff) ** 4)
    flutter = np.fft.irfft(np.fft.rfft(raw) * lp, n)
    flutter /= np.max(np.abs(flutter)) + 1e-9
    return np.clip(1.0 + 0.18 * flutter, 0.72, 1.25)


def _pink_band_shaped(
    n: int,
    rate: int,
    rng: np.random.Generator,
    peaks: list[tuple[float, float, float]],
    hp_hz: float = 140.0,
    lp_hz: float = 2500.0,
) -> np.ndarray:
    """Generate pink-sloped turbulence shaped by vocal-tract resonances with zero static floor."""
    white = rng.standard_normal(n)
    freqs = np.fft.rfftfreq(n, 1 / rate)
    spec = np.fft.rfft(white)

    # Natural -3 dB/octave airflow tilt instead of bright white static noise.
    pink_tilt = 1.0 / np.sqrt(np.maximum(freqs, 120.0) / 300.0)
    resonances = np.zeros_like(freqs)
    for centre, width, gain in peaks:
        resonances += gain * np.exp(-0.5 * ((freqs - centre) / width) ** 2)

    hp = (freqs**2) / (freqs**2 + hp_hz**2)
    lp = 1.0 / (1.0 + (freqs / lp_hz) ** 4)
    shape = pink_tilt * (0.04 + resonances) * hp * lp
    shape[0] = 0.0

    out = np.fft.irfft(spec * shape, n)
    peak = float(np.max(np.abs(out))) + 1e-9
    return out / peak


def _synthesize_breath(rate: int, rng: np.random.Generator) -> np.ndarray:
    """Synthesize a soft, time-evolving human inhale without high-frequency mic hiss."""
    dur = float(rng.uniform(0.16, 0.30))
    n = max(1, int(dur * rate))
    t = np.linspace(0.0, 1.0, n)

    # Low pharyngeal warmth early + mid open-mouth airflow shifting smoothly across time.
    early = _pink_band_shaped(
        n,
        rate,
        rng,
        peaks=[
            (rng.uniform(220, 340), 140, 0.90),
            (rng.uniform(620, 820), 210, 0.55),
        ],
        hp_hz=120.0,
        lp_hz=1850.0,
    )
    mid_open = _pink_band_shaped(
        n,
        rate,
        rng,
        peaks=[
            (rng.uniform(440, 620), 190, 0.70),
            (rng.uniform(1150, 1550), 280, 0.60),
            (min(rate * 0.4, rng.uniform(2050, 2400)), 260, 0.22),
        ],
        hp_hz=150.0,
        lp_hz=2600.0,
    )

    cross = np.sin(0.5 * np.pi * t) ** 1.3
    blended = (1.0 - 0.65 * cross) * early + (0.65 * cross) * mid_open

    peak_at = float(rng.uniform(0.42, 0.62))
    env = np.where(
        t < peak_at,
        np.maximum(0.0, np.sin(0.5 * np.pi * t / peak_at)) ** 1.7,
        0.0,
    )
    fall = t >= peak_at
    env[fall] = np.maximum(0.0, np.cos(0.5 * np.pi * (t[fall] - peak_at) / (1.0 - peak_at))) ** 2.3
    env *= _smooth_turbulence_envelope(n, rate, rng)

    out = blended * env
    return out / (float(np.max(np.abs(out))) + 1e-9)


def _rosenberg_pulses(n: int, rate: int, rng: np.random.Generator) -> np.ndarray:
    """Synthesize a smooth vocal-fold glottal flow waveform sweeping down ~255->190 Hz."""
    f_start = float(rng.uniform(240.0, 275.0))
    f_end = float(rng.uniform(180.0, 210.0))
    open_quotient = 0.62

    phases = np.zeros(n, dtype=np.float64)
    pos = 0
    while pos < n:
        frac = pos / max(1, n - 1)
        f0 = (f_start + (f_end - f_start) * frac) * float(rng.uniform(0.92, 1.08))
        period = max(24, int(round(rate / f0)))
        end = min(n, pos + period)
        local_t = np.arange(end - pos, dtype=np.float64) / period
        cycle = np.where(
            local_t < open_quotient,
            np.maximum(0.0, np.sin(np.pi * local_t / open_quotient)) ** 1.2,
            0.0,
        )
        # Smooth acoustic excitation derivative inside each glottal opening.
        amp = float(rng.uniform(0.75, 1.15))
        phases[pos:end] = np.diff(cycle, prepend=0.0) * amp
        pos += period
    return phases


def _one_soft_cough(rate: int, rng: np.random.Generator, strength: float) -> np.ndarray:
    """Synthesize a single natural female soft throat-clear/cough pulse turned slightly off-mic."""
    n = max(1, int(rng.uniform(0.13, 0.18) * rate))
    t = np.linspace(0.0, 1.0, n)

    # 1. Brief sub-glottal chest thump (115-175 Hz half-sine pressure transient).
    thump_n = min(n, max(1, int(0.032 * rate)))
    thump_t = np.linspace(0.0, 1.0, thump_n)
    thump = np.zeros(n, dtype=np.float64)
    thump[:thump_n] = np.sin(np.pi * thump_t) * np.sin(
        2.0 * np.pi * rng.uniform(125.0, 165.0) * np.arange(thump_n) / rate
    )

    # 2. Smooth vocal-fold vibration + aspiration turbulence filtered through female throat formants.
    glottal = _rosenberg_pulses(n, rate, rng)
    turb = _pink_band_shaped(
        n,
        rate,
        rng,
        peaks=[
            (rng.uniform(480, 620), 170, 1.0),
            (rng.uniform(1280, 1520), 230, 0.72),
            (rng.uniform(2100, 2450), 280, 0.30),
        ],
        hp_hz=150.0,
        lp_hz=2350.0,
    )
    freqs = np.fft.rfftfreq(n, 1 / rate)
    formants = (
        1.0 * np.exp(-0.5 * ((freqs - rng.uniform(500, 620)) / 180) ** 2)
        + 0.70 * np.exp(-0.5 * ((freqs - rng.uniform(1320, 1540)) / 240) ** 2)
        + 0.25 * np.exp(-0.5 * ((freqs - rng.uniform(2250, 2500)) / 280) ** 2)
    )
    formants *= (freqs**2) / (freqs**2 + 120.0**2)
    formants *= 1.0 / (1.0 + (freqs / 2200.0) ** 4)
    voiced = np.fft.irfft(np.fft.rfft(glottal) * formants, n)
    voiced /= float(np.max(np.abs(voiced))) + 1e-9

    # Natural burst-then-decay envelope without harsh sample-level clicks.
    burst_env = np.where(
        t < 0.14,
        np.maximum(0.0, np.sin(0.5 * np.pi * t / 0.14)) ** 1.4,
        np.exp(-4.2 * (t - 0.14)),
    )
    voice_env = np.where(
        t < 0.22,
        np.maximum(0.0, np.sin(0.5 * np.pi * t / 0.22)),
        np.maximum(0.0, np.cos(0.5 * np.pi * (t - 0.22) / 0.78)) ** 2.2,
    )
    fade_out = np.cos(0.5 * np.pi * np.clip((t - 0.85) / 0.15, 0.0, 1.0))

    raw = (0.35 * thump + 0.42 * turb * burst_env + 0.45 * voiced * voice_env) * fade_out
    return raw / (float(np.max(np.abs(raw))) + 1e-9) * strength


def _synthesize_cough(rate: int, rng: np.random.Generator) -> np.ndarray:
    """Synthesize a soft off-mic throat clear or gentle dry cough plus quiet recovery breath."""
    parts: list[np.ndarray] = [_one_soft_cough(rate, rng, 1.0)]
    if rng.random() < 0.55:
        gap = np.zeros(int(rng.uniform(0.085, 0.125) * rate))
        parts.extend([gap, _one_soft_cough(rate, rng, float(rng.uniform(0.52, 0.68)))])

    # Tiny quiet recovery intake after clearing throat.
    parts.extend([np.zeros(int(0.075 * rate)), 0.18 * _synthesize_breath(rate, rng)])
    combined = np.concatenate(parts)

    # Off-mic warmth: gentle high-shelf rolloff above 2.1 kHz so it sits naturally behind the phone.
    freqs = np.fft.rfftfreq(len(combined), 1 / rate)
    off_mic = 1.0 / (1.0 + (freqs / 2150.0) ** 3)
    warm = np.fft.irfft(np.fft.rfft(combined) * off_mic, len(combined))
    return warm / (float(np.max(np.abs(warm))) + 1e-9)


def breath_variants(rate: int) -> list[np.ndarray]:
    """Return cached synthetic breath waveforms normalized to peak 1.0."""
    key = ("breath", rate)
    if key not in _CACHE:
        _CACHE[key] = [
            _synthesize_breath(rate, np.random.default_rng(100 + seed)) for seed in range(10)
        ]
    return _CACHE[key]


def cough_variants(rate: int) -> list[np.ndarray]:
    """Return cached synthetic soft off-mic cough variants normalized to peak 1.0."""
    key = ("cough", rate)
    if key not in _CACHE:
        _CACHE[key] = [
            _synthesize_cough(rate, np.random.default_rng(500 + seed)) for seed in range(8)
        ]
    return _CACHE[key]


def _rms_db(samples: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(samples * samples)) + 1e-9) - 20 * np.log10(32768))


def _to_int16_bytes(samples: np.ndarray) -> bytes:
    if len(samples) == 0:
        return b""
    return np.clip(np.round(samples), -32768, 32767).astype(np.int16).tobytes()


class Humanizer:
    """Stateful per-call breath and subtle mid-speech cough injector."""

    def __init__(self, rate: int, rng: random.Random | None = None) -> None:
        self.rate = rate
        self.rng = rng or random.Random()
        self.block = max(1, int(rate * _BLOCK_S))
        self.replies = 0
        self.coughed = False
        self.speech_db = _DEFAULT_SPEECH_DBFS
        self._voiced_s = 0.0
        self.since_breath = 0.0
        self._held = np.zeros(0)
        self._partial = np.zeros(0)
        self._spoken = False

    def _scaled_clip(self, clip: np.ndarray, under_db: float) -> np.ndarray:
        level = 10 ** ((self.speech_db - under_db) / 20) * 32768
        rms = float(np.sqrt(np.mean(clip * clip)) + 1e-9)
        return clip * (level / rms)

    def _pick_breath_for_room(self, room: int, under_db: float) -> np.ndarray:
        # Never slice a breath clip down to a harsh short pop; pick one that naturally fits.
        fitting = [c for c in breath_variants(self.rate) if len(c) <= room]
        if not fitting:
            return np.zeros(0)
        return self._scaled_clip(self.rng.choice(fitting).copy(), under_db)

    def start_reply(self) -> bytes:
        self.replies += 1
        self._held = np.zeros(0)
        self._partial = np.zeros(0)
        self._spoken = False

        # Fallback gentle pre-reply cough in Reply 3+ if no mid-speech clause pause triggered it yet.
        if (
            not self.coughed
            and self.replies >= 3
            and self._voiced_s >= 0.3
            and self.rng.random() < cough_chance()
        ):
            self.coughed = True
            self.since_breath = 0.0
            clip = self._scaled_clip(self.rng.choice(cough_variants(self.rate)).copy(), _COUGH_UNDER_DB)
            pad = np.zeros(int(0.18 * self.rate))
            return _to_int16_bytes(np.concatenate([clip, pad]))

        if (
            self.replies > 1
            and self._voiced_s >= 0.3
            and self.rng.random() < breath_chance() * 0.45
        ):
            self.since_breath = 0.0
            clip = self._scaled_clip(
                self.rng.choice(breath_variants(self.rate)).copy(), _PRE_BREATH_UNDER_DB
            )
            pad = np.zeros(int(0.05 * self.rate))
            return _to_int16_bytes(np.concatenate([clip, pad]))
        return b""

    def feed(self, pcm: bytes) -> bytes:
        if not pcm:
            return b""
        samples = np.concatenate(
            [self._partial, np.frombuffer(pcm, dtype=np.int16).astype(np.float64)]
        )
        whole = (len(samples) // self.block) * self.block
        self._partial = samples[whole:]

        out: list[np.ndarray] = []
        for idx in range(0, whole, self.block):
            block = samples[idx : idx + self.block]
            db = _rms_db(block)
            if db < _SILENCE_DBFS:
                if self._spoken:
                    self._held = np.concatenate([self._held, block])
                else:
                    out.append(block)
                continue

            if len(self._held):
                out.append(self._release(allow_sounds=True))
            self._spoken = True
            self._voiced_s += _BLOCK_S
            self.since_breath += _BLOCK_S
            # Track loudness strictly from genuinely voiced speech blocks.
            if db > _SPEECH_CALIBRATION_FLOOR_DBFS:
                alpha = 0.12 if abs(self.speech_db - db) > 2.5 else 0.02
                self.speech_db = (1 - alpha) * self.speech_db + alpha * db
            out.append(block)

        return _to_int16_bytes(np.concatenate(out) if out else np.zeros(0))

    def _release(self, *, allow_sounds: bool) -> np.ndarray:
        held, self._held = self._held, np.zeros(0)
        pause = len(held) / self.rate
        if not allow_sounds or self._voiced_s < 0.3:
            return held

        # Primary natural cough placement: mid-speech at an inter-clause pause on Reply 2+.
        if (
            not self.coughed
            and self.replies >= 2
            and pause >= _MIN_COUGH_PAUSE_S
            and self._voiced_s >= 1.8
            and self.rng.random() < cough_chance()
        ):
            self.coughed = True
            self.since_breath = 0.0
            clip = self._scaled_clip(
                self.rng.choice(cough_variants(self.rate)).copy(), _COUGH_UNDER_DB
            )
            pre = np.zeros(int(0.07 * self.rate))
            post = np.zeros(int(0.11 * self.rate))
            return np.concatenate([pre, clip, post])

        if (
            pause >= _MIN_BREATH_PAUSE_S
            and self.since_breath >= _SPEECH_BETWEEN_BREATHS_S
            and self.rng.random() < breath_chance()
        ):
            lead = int(_LEAD_S * self.rate)
            pre_pad = int(_PRE_PAD_S * self.rate)
            room = len(held) - lead - pre_pad
            if room > 0:
                breath = self._pick_breath_for_room(room, _MID_BREATH_UNDER_DB)
                end = len(held) - lead
                if len(breath) > 0 and end - len(breath) >= pre_pad:
                    held = held.copy()
                    held[end - len(breath) : end] += breath
                    self.since_breath = 0.0
        return held

    def end_reply(self) -> bytes:
        tail = np.concatenate([self._release(allow_sounds=False), self._partial])
        self._partial = np.zeros(0)
        return _to_int16_bytes(tail)

    def drop(self) -> None:
        self._held = np.zeros(0)
        self._partial = np.zeros(0)


class HumanTouchProcessor(FrameProcessor):
    """Pipeline processor right after SarvamTTSService to add natural breaths and soft cough."""

    def __init__(self, rate: int = 24000, **kwargs) -> None:
        super().__init__(name="HumanTouch", **kwargs)
        self._rate = rate
        self._humanizer = Humanizer(rate)
        self._context_id: str | None = None

    async def _push_pcm(self, pcm: bytes, direction: FrameDirection) -> None:
        if pcm:
            await self.push_frame(
                TTSAudioRawFrame(pcm, self._rate, 1, context_id=self._context_id),
                direction,
            )

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, InterruptionFrame):
            self._humanizer.drop()
            await self.push_frame(frame, direction)
        elif isinstance(frame, TTSStartedFrame):
            self._context_id = getattr(frame, "context_id", None)
            await self.push_frame(frame, direction)
            await self._push_pcm(self._humanizer.start_reply(), direction)
        elif (
            isinstance(frame, TTSAudioRawFrame)
            and frame.sample_rate == self._rate
            and frame.num_channels == 1
        ):
            self._context_id = getattr(frame, "context_id", None) or self._context_id
            await self._push_pcm(self._humanizer.feed(frame.audio), direction)
        elif isinstance(frame, TTSStoppedFrame):
            await self._push_pcm(self._humanizer.end_reply(), direction)
            await self.push_frame(frame, direction)
        else:
            await self.push_frame(frame, direction)
