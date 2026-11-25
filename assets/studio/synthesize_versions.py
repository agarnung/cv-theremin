"""Generate several theremin versions from the same whistle recording.

Each version changes the pitch-tracking method, correlation threshold, mapping,
quantization and timbre so the user can audition and pick one.
"""

from __future__ import annotations

import argparse
import html
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, find_peaks, medfilt, sosfilt

SR = 48000
FRAME = 2048
HOP = 512
MIN_RMS = 0.0025

E4_D5 = np.array([329.63, 349.23, 392.00, 440.00, 493.88, 523.25, 587.33])
C4_E5 = np.array([261.63, 293.66, 329.63, 349.23, 392.00, 440.00,
                   493.88, 523.25, 587.33, 659.26])
CHROMATIC = 300.0 * 2.0 ** (np.arange(12) / 12.0)


def load_audio(video: Path) -> np.ndarray:
    wav = Path("/tmp/versions_whistle.wav")
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(video),
         "-vn", "-ac", "1", "-ar", str(SR), str(wav)],
        check=True,
    )
    with wave.open(str(wav)) as handle:
        raw = handle.readframes(handle.getnframes())
    x = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    sos = butter(4, [200, 1600], btype="bandpass", fs=SR, output="sos")
    return sosfilt(sos, x)


def _append(times, freqs, levels, start, freq, rms):
    if 150 < freq < 1200:
        times.append((start + FRAME / 2) / SR)
        freqs.append(freq)
        levels.append(rms)


def _parabolic(values, index):
    if 0 < index < len(values) - 1:
        a, b, c = values[index - 1], values[index], values[index + 1]
        den = a - 2 * b + c
        if abs(den) > 1e-12:
            return index + 0.5 * (a - c) / den
    return index


def track_autocorr(x: np.ndarray, threshold=0.3):
    times, freqs, levels = [], [], []
    lo, hi = int(SR / 1200), int(SR / 150)
    for start in range(0, len(x) - FRAME, HOP):
        seg = x[start:start + FRAME] * np.hanning(FRAME)
        rms = float(np.sqrt(np.mean(seg ** 2)))
        if rms < MIN_RMS:
            continue
        ac = np.correlate(seg, seg, "full")[FRAME - 1:]
        if ac[0] <= 0:
            continue
        ac /= ac[0]
        peaks, _ = find_peaks(ac[lo:hi], height=threshold)
        if len(peaks) == 0:
            continue
        lag = lo + int(peaks[0])
        lag = _parabolic(ac, lag)
        _append(times, freqs, levels, start, SR / lag, rms)
    return np.array(times), np.array(freqs), np.array(levels)


def track_yin(x: np.ndarray, threshold=0.15):
    times, freqs, levels = [], [], []
    n = FRAME
    for start in range(0, len(x) - n, HOP):
        seg = x[start:start + n]
        rms = float(np.sqrt(np.mean(seg ** 2)))
        if rms < MIN_RMS:
            continue
        spectrum = np.fft.rfft(seg, 2 * n)
        ac = np.fft.irfft(spectrum * np.conj(spectrum))[:n]
        cum = np.cumsum(seg ** 2)
        d = np.zeros(n)
        for tau in range(1, n):
            d[tau] = (cum[n - tau - 1] + (cum[n - 1] - cum[tau - 1])
                      - 2.0 * ac[tau])
        cmnd = np.ones(n)
        cumd = np.cumsum(d[1:])
        for tau in range(1, n):
            if cumd[tau - 1] > 0:
                cmnd[tau] = d[tau] * tau / cumd[tau - 1]
        tau = None
        for t in range(2, n - 1):
            if cmnd[t] < threshold:
                while t + 1 < n and cmnd[t + 1] < cmnd[t]:
                    t += 1
                tau = t
                break
        if tau is None:
            continue
        tau = _parabolic(cmnd, tau)
        _append(times, freqs, levels, start, SR / tau, rms)
    return np.array(times), np.array(freqs), np.array(levels)


def track_hps(x: np.ndarray):
    times, freqs, levels = [], [], []
    frame = 4096
    for start in range(0, len(x) - frame, HOP):
        seg = x[start:start + frame] * np.hanning(frame)
        rms = float(np.sqrt(np.mean(seg ** 2)))
        if rms < MIN_RMS:
            continue
        spec = np.abs(np.fft.rfft(seg))
        hps = spec.copy()
        for harmonic in (2, 3, 4, 5):
            decimated = spec[::harmonic]
            hps[:len(decimated)] *= decimated
        lo, hi = int(150 * frame / SR), int(1200 * frame / SR)
        index = int(np.argmax(hps[lo:hi])) + lo
        index = _parabolic(np.log(hps + 1e-12), index)
        _append(times, freqs, levels, start, index * SR / frame, rms)
    return np.array(times), np.array(freqs), np.array(levels)


def track_cepstrum(x: np.ndarray):
    times, freqs, levels = [], [], []
    for start in range(0, len(x) - FRAME, HOP):
        seg = x[start:start + FRAME] * np.hanning(FRAME)
        rms = float(np.sqrt(np.mean(seg ** 2)))
        if rms < MIN_RMS:
            continue
        spec = np.abs(np.fft.rfft(seg))
        cep = np.fft.irfft(np.log(spec + 1e-12))
        lo, hi = int(SR / 1200), int(SR / 150)
        index = int(np.argmax(cep[lo:hi])) + lo
        index = _parabolic(cep, index)
        _append(times, freqs, levels, start, SR / index, rms)
    return np.array(times), np.array(freqs), np.array(levels)


def map_pitch(freqs, notes, continuous=False):
    lo, hi = np.percentile(freqs, [5, 95])
    target_lo, target_hi = float(np.min(notes)), float(np.max(notes))
    if hi - lo < 1e-6:
        mapped = np.full(len(freqs), target_lo)
    else:
        mapped = target_lo * (target_hi / target_lo) ** (
            (np.log(freqs) - np.log(lo)) / (np.log(hi) - np.log(lo))
        )
        mapped = np.clip(medfilt(mapped, 5), target_lo, target_hi)
    if continuous:
        return mapped
    return np.array([
        min(notes, key=lambda n: abs(np.log(n) - np.log(f))) for f in mapped
    ])


def quantize_notes(times, quant):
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


def render(times, levels, pitch, *, floor=0.55, vibrato=0.0035,
           harmonics=(0.05, 0.015), noise=0.0):
    duration = float(times[-1]) + 0.25
    grid = np.arange(0.0, duration, 1.0 / SR)
    freq = np.interp(grid, times, pitch, left=pitch[0], right=pitch[-1])
    amp = np.interp(grid, times, levels, left=0.0, right=0.0)
    win = max(1, int(0.05 * SR))
    amp = np.convolve(amp, np.ones(win) / win, mode="same")
    peak = float(np.max(amp))
    if peak > 0:
        amp /= peak
    amp = floor + (1.0 - floor) * amp
    fade = int(0.02 * SR)
    if fade:
        amp[:fade] *= np.linspace(0, 1, fade, endpoint=False)
        amp[-fade:] *= np.linspace(1, 0, fade, endpoint=False)
    vibrato_signal = 1.0 + vibrato * np.sin(2 * np.pi * 5.2 * grid)
    phase = 2 * np.pi * np.cumsum(freq * vibrato_signal) / SR
    out = np.sin(phase)
    for order, gain in enumerate(harmonics, start=2):
        out += gain * np.sin(order * phase)
    if noise > 0:
        rng = np.random.default_rng(7)
        breath = rng.normal(0, 1, len(grid))
        breath = sosfilt(butter(2, [200, 1500], btype="bandpass",
                               fs=SR, output="sos"), breath)
        breath /= max(float(np.max(np.abs(breath))), 1e-9)
        out += noise * breath
    out *= amp
    for delay, gain in ((0.017, 0.18), (0.029, 0.13), (0.041, 0.09)):
        d = int(delay * SR)
        out[d:] += gain * out[:-d]
    peak = float(np.max(np.abs(out)))
    if peak > 0:
        out *= 0.89 / peak
    return out


def write_wav(path: Path, mono: np.ndarray) -> None:
    stereo = np.stack([mono, mono], axis=1)
    pcm = np.clip(stereo, -1, 1)
    pcm = (pcm * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(SR)
        handle.writeframes(pcm.tobytes())


VERSIONS = [
    ("01_autocorr_t030_quant_sine", "autocorr", 0.30, E4_D5, False, "sine",
     "Autocorrelación umbral 0.30, cuantizada E4-D5, seno con vibrato."),
    ("02_autocorr_t040_quant_sine", "autocorr", 0.40, E4_D5, False, "sine",
     "Autocorrelación umbral 0.40, cuantizada E4-D5."),
    ("03_autocorr_t050_quant_sine", "autocorr", 0.50, E4_D5, False, "sine",
     "Autocorrelación umbral 0.50 (más estricto), cuantizada E4-D5."),
    ("04_yin_t010_quant_sine", "yin", 0.10, E4_D5, False, "sine",
     "YIN umbral 0.10, cuantizada E4-D5."),
    ("05_yin_t015_quant_sine", "yin", 0.15, E4_D5, False, "sine",
     "YIN umbral 0.15, cuantizada E4-D5."),
    ("06_yin_t020_quant_sine", "yin", 0.20, E4_D5, False, "sine",
     "YIN umbral 0.20 (más estricto), cuantizada E4-D5."),
    ("07_hps_quant_sine", "hps", 0.0, E4_D5, False, "sine",
     "Harmonic Product Spectrum, cuantizada E4-D5."),
    ("08_cepstrum_quant_sine", "cepstrum", 0.0, E4_D5, False, "sine",
     "Cepstrum, cuantizada E4-D5."),
    ("09_autocorr_t030_cont_sine", "autocorr", 0.30, E4_D5, True, "sine",
     "Autocorrelación umbral 0.30, continua (sin cuantizar)."),
    ("10_yin_t015_cont_sine", "yin", 0.15, E4_D5, True, "sine",
     "YIN umbral 0.15, continua (sin cuantizar)."),
    ("11_autocorr_t030_quant_c4e5", "autocorr", 0.30, C4_E5, False, "sine",
     "Autocorrelación 0.30, cuantizada C4-E5 (rango más ancho)."),
    ("12_autocorr_t030_quant_chromatic", "autocorr", 0.30, CHROMATIC, False, "sine",
     "Autocorrelación 0.30, cuantizada cromática 300-568 Hz."),
    ("13_yin_t015_quant_breathy", "yin", 0.15, E4_D5, False, "breathy",
     "YIN 0.15, cuantizada E4-D5, timbre con soplo."),
    ("14_hps_quant_organ", "hps", 0.0, E4_D5, False, "organ",
     "HPS, cuantizada E4-D5, armónicos tipo órgano."),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video", nargs="?",
                        default="media/silbido.mp4")
    parser.add_argument("--out", default="versions")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    audio = load_audio(Path(args.video).expanduser())
    trackers = {
        "autocorr": track_autocorr,
        "yin": track_yin,
        "hps": track_hps,
        "cepstrum": track_cepstrum,
    }
    rows = []
    for name, method, threshold, notes, continuous, timbre, description in VERSIONS:
        tracker = trackers[method]
        times, freqs, levels = (
            tracker(audio, threshold) if method in ("autocorr", "yin")
            else tracker(audio)
        )
        if len(times) == 0:
            print("skip", name)
            continue
        pitch = map_pitch(freqs, notes, continuous)
        kwargs = {"floor": 0.55, "vibrato": 0.0035,
                  "harmonics": (0.05, 0.015), "noise": 0.0}
        if timbre == "breathy":
            kwargs["noise"] = 0.025
        if timbre == "organ":
            kwargs["harmonics"] = (0.12, 0.06, 0.03)
        rendered = render(times, levels, pitch, **kwargs)
        wav = out / f"{name}.wav"
        write_wav(wav, rendered)
        note_seq, _, _ = quantize_notes(times, map_pitch(freqs, notes, False))
        rows.append((name, description, len(rendered) / SR, note_seq))
        print(f"{name}: {len(rendered) / SR:.1f} s, notes {len(note_seq)}")

    lines = [
        "<!doctype html><meta charset='utf-8'>",
        "<title>Versiones theremin</title>",
        "<style>body{font-family:system-ui,sans-serif;max-width:980px;margin:2rem auto;"
        "background:#111;color:#eee}td{padding:.5rem;border-bottom:1px solid #333}"
        "audio{width:360px}small{color:#aaa}</style>",
        "<h1>Versiones del theremin</h1>",
        "<p>Fuente: <code>silbido.mp4</code>. Prueba y elige.</p>",
        "<table><tr><th>#</th><th>Versión</th><th>Audio</th></tr>",
    ]
    for name, description, duration, note_seq in rows:
        lines.append(
            f"<tr><td>{html.escape(name)}</td><td>{html.escape(description)}"
            f"<br><small>{duration:.1f} s · {len(note_seq)} notas</small></td>"
            f"<td><audio controls preload='none' src='{html.escape(name)}.wav'></audio></td></tr>"
        )
    lines.append("</table>")
    (out / "index.html").write_text("\n".join(lines), encoding="utf-8")
    print(f"index: {out / 'index.html'}")

    audition = out / "audition.mp3"
    try:
        import asyncio

        async def label(index, text):
            mp3 = out / f"label_{index:02d}.mp3"
            wav = out / f"label_{index:02d}.wav"
            proc = await asyncio.create_subprocess_exec(
                "/tmp/ttsenv/bin/edge-tts", "--voice", "es-ES-AlvaroNeural",
                "--text", text, "--write-media", str(mp3),
            )
            await proc.wait()
            subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                 "-i", str(mp3), "-ar", "48000", "-ac", "2", str(wav)],
                check=True,
            )
            return wav

        async def make_labels():
            tasks = [
                label(i, f"Versión {i}. {description}")
                for i, (name, description, _, _) in enumerate(rows, 1)
            ]
            return await asyncio.gather(*tasks)

        labels = asyncio.run(make_labels())
        concat = out / "concat.txt"
        with open(concat, "w", encoding="utf-8") as handle:
            for i, (name, _, _, _) in enumerate(rows, 1):
                handle.write(f"file '{labels[i-1].resolve()}'\n")
                handle.write(f"file '{(out / (name + '.wav')).resolve()}'\n")
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
             "-f", "concat", "-safe", "0", "-i", str(concat),
             "-ar", "48000", "-ac", "2", "-c:a", "libmp3lame", "-b:a", "192k",
             str(audition)],
            check=True,
        )
        print(f"audition: {audition}")
    except Exception as exc:
        print(f"audition skipped: {exc}")


if __name__ == "__main__":
    main()
