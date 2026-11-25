"""Synthesize a theremin-like 'Somewhere Over the Rainbow' melody.

Uses only the quantized C-major notes available with the current config
(261.63-659.27 Hz).  Two deliberate, very slight human errors are included:
one wrong note (F4 instead of the final G4 of the first phrase) and one
60 ms late entry before the final A4.
"""

from __future__ import annotations

import argparse
import wave
from pathlib import Path

import numpy as np

SR = 48000
BPM = 66.0
BEAT = 60.0 / BPM

NOTES = {
    "C4": 261.63,
    "D4": 293.67,
    "E4": 329.63,
    "F4": 349.23,
    "G4": 392.00,
    "A4": 440.01,
    "B4": 493.89,
    "C5": 523.26,
    "D5": 587.34,
    "E5": 659.27,
    "REST": 0.0,
}

MELODY = [
    ("E4", 1.00), ("G4", 1.00), ("E4", 1.00), ("G4", 1.00),
    ("E4", 1.00), ("G4", 1.00), ("E4", 1.00), ("G4", 1.00),
    ("F4", 1.00), ("G4", 1.00), ("F4", 1.00), ("G4", 1.00),
    ("F4", 1.00), ("G4", 1.00), ("F4", 1.00), ("F4", 2.00),
    ("A4", 1.00), ("A4", 1.00), ("G4", 1.00), ("C5", 1.00),
    ("C5", 1.00), ("B4", 1.00), ("G4", 1.00), ("A4", 1.00),
    ("B4", 1.00), ("C5", 1.00), ("C5", 1.00), ("A4", 1.00),
    ("G4", 1.00), ("REST", 0.066), ("A4", 2.00),
]


def envelope(n: int, attack: int = 720, release: int = 1440) -> np.ndarray:
    env = np.ones(n, dtype=np.float64)
    attack = min(attack, n)
    release = min(release, n)
    if attack:
        env[:attack] = np.linspace(0.0, 1.0, attack, endpoint=False)
    if release:
        env[-release:] *= np.linspace(1.0, 0.0, release, endpoint=False)
    return env


def render() -> np.ndarray:
    total = int(round(sum(beats for _, beats in MELODY) * BEAT * SR))
    out = np.zeros(total + int(0.5 * SR), dtype=np.float64)
    cursor = int(0.35 * SR)
    phase = 0.0
    rng = np.random.default_rng(7)

    for index, (name, beats) in enumerate(MELODY):
        n = int(round(beats * BEAT * SR))
        if name == "REST":
            cursor += n
            continue

        freq = NOTES[name]
        t = np.arange(n, dtype=np.float64) / SR
        vibrato = 1.0 + 0.004 * np.sin(2.0 * np.pi * 5.1 * t + rng.uniform(0, 2 * np.pi))
        phase_local = phase + 2.0 * np.pi * np.cumsum(freq * vibrato) / SR
        tone = (
            np.sin(phase_local)
            + 0.055 * np.sin(2.0 * phase_local)
            + 0.018 * np.sin(3.0 * phase_local)
        )
        phase = float(phase_local[-1]) % (2.0 * np.pi)
        level = 0.88 + 0.08 * rng.random()
        note = tone * envelope(n) * level
        out[cursor:cursor + n] += note
        cursor += n

    peak = float(np.max(np.abs(out)))
    if peak > 0:
        out *= 0.89 / peak

    left = out.copy()
    right = out.copy()
    for delay_s, gain in ((0.017, 0.24), (0.029, 0.19), (0.041, 0.14), (0.053, 0.10)):
        d = int(delay_s * SR)
        left[d:] += gain * out[:-d]
        right[d + 37:] += gain * out[:-(d + 37)]
    left *= 0.89 / max(float(np.max(np.abs(left))), 1e-9)
    right *= 0.89 / max(float(np.max(np.abs(right))), 1e-9)
    return np.stack([left, right], axis=1)


def write_wav(path: Path, samples: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(samples, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(SR)
        handle.writeframes(pcm.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "output",
        nargs="?",
        default="pruebas/somewhere_over_the_rainbow_theremin.wav",
    )
    args = parser.parse_args()
    samples = render()
    output = Path(args.output).expanduser()
    write_wav(output, samples)
    copy = Path(__file__).with_name(output.name)
    write_wav(copy, samples)
    print(f"{output} ({len(samples) / SR:.1f} s)")
    print(f"{copy}")


if __name__ == "__main__":
    main()
