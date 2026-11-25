"""Re-synthesize a whistled melody with the cv-theremin sound engine.

Extracts the pitch contour from a whistle recording, transposes it to 300-600 Hz,
quantizes it to the configured discrete notes, and renders a theremin-like WAV.
"""

from __future__ import annotations

import argparse
import subprocess
import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, find_peaks, medfilt, sosfilt

SR = 48000
FRAME = 2048
HOP = 512
MIN_RMS = 0.0025
NOTES = np.array([329.63, 349.23, 392.00, 440.00, 493.88, 523.25, 587.33])


def load_audio(video: Path) -> np.ndarray:
    wav = Path("/tmp/whistle_extract.wav")
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(video),
         "-vn", "-ac", "1", "-ar", str(SR), str(wav)],
        check=True,
    )
    with wave.open(str(wav)) as handle:
        raw = handle.readframes(handle.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0


def track_pitch(x: np.ndarray):
    sos = butter(4, [200, 1600], btype="bandpass", fs=SR, output="sos")
    x = sosfilt(sos, x)
    times, freqs, levels = [], [], []
    for start in range(0, len(x) - FRAME, HOP):
        seg = x[start:start + FRAME] * np.hanning(FRAME)
        rms = float(np.sqrt(np.mean(seg ** 2)))
        if rms < MIN_RMS:
            continue
        ac = np.correlate(seg, seg, "full")[FRAME - 1:]
        if ac[0] <= 0:
            continue
        ac /= ac[0]
        lo, hi = int(SR / 1200), int(SR / 150)
        peaks, _ = find_peaks(ac[lo:hi], height=0.25)
        if len(peaks) == 0:
            continue
        lag = lo + int(peaks[0])
        if 0 < lag < len(ac) - 1:
            a, b, c = ac[lag - 1], ac[lag], ac[lag + 1]
            den = a - 2 * b + c
            if abs(den) > 1e-12:
                lag = lag + 0.5 * (a - c) / den
        freq = SR / lag
        if 150 < freq < 1200:
            times.append((start + FRAME / 2) / SR)
            freqs.append(freq)
            levels.append(rms)
    return np.array(times), np.array(freqs), np.array(levels)


def map_continuous(freqs: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(freqs, [5, 95])
    if hi - lo < 1e-6:
        return np.full(len(freqs), 300.0)
    mapped = 300.0 * (600.0 / 300.0) ** (
        (np.log(freqs) - np.log(lo)) / (np.log(hi) - np.log(lo))
    )
    return np.clip(medfilt(mapped, 5), 300.0, 600.0)


def map_and_quantize(freqs: np.ndarray) -> np.ndarray:
    mapped = map_continuous(freqs)
    return np.array([
        min(NOTES, key=lambda n: abs(np.log(n) - np.log(f))) for f in mapped
    ])


def quantize_notes(times: np.ndarray, quant: np.ndarray):
    notes, starts, ends = [], [], []
    i = 0
    while i < len(quant):
        j = i + 1
        while j < len(quant) and abs(quant[j] - quant[i]) < 0.5:
            j += 1
        if times[j - 1] - times[i] >= 0.06:
            notes.append(float(quant[i]))
            starts.append(float(times[i]))
            ends.append(float(times[j - 1]))
        i = j
    return notes, starts, ends


def render_sustained(times, levels, quant):
    duration = float(times[-1]) + 0.25
    grid = np.arange(0.0, duration, 1.0 / SR)
    freq = np.interp(grid, times, quant, left=quant[0], right=quant[-1])
    amp = np.interp(grid, times, levels, left=0.0, right=0.0)
    win = max(1, int(0.05 * SR))
    amp = np.convolve(amp, np.ones(win) / win, mode="same")
    peak = float(np.max(amp))
    if peak > 0:
        amp /= peak
    amp = 0.55 + 0.45 * amp
    fade = int(0.02 * SR)
    if fade:
        amp[:fade] *= np.linspace(0, 1, fade, endpoint=False)
        amp[-fade:] *= np.linspace(1, 0, fade, endpoint=False)
    vibrato = 1.0 + 0.0035 * np.sin(2 * np.pi * 5.2 * grid)
    phase = 2 * np.pi * np.cumsum(freq * vibrato) / SR
    out = np.sin(phase) + 0.05 * np.sin(2 * phase) + 0.015 * np.sin(3 * phase)
    out *= amp
    for delay, gain in ((0.017, 0.18), (0.029, 0.13), (0.041, 0.09)):
        d = int(delay * SR)
        out[d:] += gain * out[:-d]
    peak = float(np.max(np.abs(out)))
    if peak > 0:
        out *= 0.89 / peak
    return out


def write_wav(path: Path, mono: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stereo = np.stack([mono, mono], axis=1)
    pcm = np.clip(stereo, -1, 1)
    pcm = (pcm * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(SR)
        handle.writeframes(pcm.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video", nargs="?",
                        default="media/silbido.mp4")
    parser.add_argument("--output",
                        default="pruebas/somewhere_over_the_rainbow_whistle_theremin.wav")
    args = parser.parse_args()
    audio = load_audio(Path(args.video).expanduser())
    times, freqs, levels = track_pitch(audio)
    pitch = map_and_quantize(freqs)
    notes, starts, ends = quantize_notes(times, pitch)
    rendered = render_sustained(times, levels, pitch)
    output = Path(args.output).expanduser()
    write_wav(output, rendered)
    write_wav(Path(__file__).with_name(output.name), rendered)
    print(f"whistle {len(audio) / SR:.2f} s, voiced {len(freqs)} frames, "
          f"notes {len(notes)}, out {len(rendered) / SR:.2f} s")
    print(" ".join(f"{n:.2f}" for n in notes))
    print("starts", " ".join(f"{s:.2f}" for s in starts))
    print("durs", " ".join(f"{e - s:.2f}" for s, e in zip(starts, ends)))


if __name__ == "__main__":
    main()
