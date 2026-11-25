"""Note-segmented theremin synthesis from silbido_notas.mp4.

Detects the discrete notes, adds portamento between them, extends the last note,
and renders continuous theremin audio with the cv-theremin engine.
"""

from __future__ import annotations

import argparse
import asyncio
import html
import subprocess
from pathlib import Path

import numpy as np
from scipy.signal import butter, medfilt, sosfilt

from synthesize_versions import (
    CHROMATIC,
    C4_E5,
    E4_D5,
    load_audio,
    track_autocorr,
    write_wav,
)

SR = 48000


def segment_notes(times, freqs, levels, gap=0.06, pitch_tol=0.6):
    notes = []
    current = None
    for time, freq, level in zip(times, freqs, levels):
        if current is None:
            current = {"freqs": [freq], "levels": [level],
                       "start": time, "end": time}
            continue
        gap_ok = time - current["end"] <= gap
        pitch_ok = abs(12 * np.log2(freq / np.median(current["freqs"]))) <= pitch_tol
        if gap_ok and pitch_ok:
            current["freqs"].append(freq)
            current["levels"].append(level)
            current["end"] = time
        else:
            notes.append(current)
            current = {"freqs": [freq], "levels": [level],
                       "start": time, "end": time}
    if current is not None:
        notes.append(current)
    result = []
    for note in notes:
        if note["end"] - note["start"] < 0.05:
            continue
        result.append({
            "pitch": float(np.median(note["freqs"])),
            "level": float(np.median(note["levels"])),
            "start": float(note["start"]),
            "end": float(note["end"]),
        })
    return result


def map_notes(notes, scale, continuous):
    pitches = np.array([note["pitch"] for note in notes])
    lo, hi = np.percentile(pitches, [5, 95])
    target_lo, target_hi = float(np.min(scale)), float(np.max(scale))
    if hi - lo < 1e-6:
        mapped = np.full(len(pitches), target_lo)
    else:
        mapped = target_lo * (target_hi / target_lo) ** (
            (np.log(pitches) - np.log(lo)) / (np.log(hi) - np.log(lo))
        )
        mapped = np.clip(medfilt(mapped, 3), target_lo, target_hi)
    if continuous:
        values = mapped
    else:
        values = np.array([
            min(scale, key=lambda n: abs(np.log(n) - np.log(f))) for f in mapped
        ])
    for note, value in zip(notes, values):
        note["target"] = float(value)
    return notes


def render_notes(notes, glide=0.10, tail=2.0, floor=0.55, vibrato=0.0035,
                 harmonics=(0.05, 0.015), noise=0.0):
    end = notes[-1]["end"] + tail
    grid = np.arange(0.0, end, 1.0 / SR)
    freq = np.zeros(len(grid))
    amp = np.zeros(len(grid))
    prev_target = notes[0]["target"]
    for index, note in enumerate(notes):
        start = int(note["start"] * SR)
        stop = int(note["end"] * SR)
        stop = min(len(grid), max(start + 1, stop))
        target = note["target"]
        n = stop - start
        if n <= 0:
            continue
        glide_n = min(n, max(1, int(glide * SR)))
        glide_curve = np.geomspace(prev_target, target, glide_n)
        freq[start:start + glide_n] = glide_curve
        if glide_n < n:
            freq[start + glide_n:stop] = target
        next_start = (int(notes[index + 1]["start"] * SR)
                      if index + 1 < len(notes) else stop)
        hold_stop = min(len(grid), max(stop, next_start))
        freq[stop:hold_stop] = target
        amp[start:hold_stop] = note["level"]
        prev_target = target
    last = notes[-1]
    start = int(last["start"] * SR)
    stop = int(last["end"] * SR)
    if stop < len(grid):
        freq[stop:] = last["target"]
        fade = np.linspace(1.0, 0.0, len(grid) - stop, endpoint=True)
        amp[stop:] = last["level"] * fade
    win = max(1, int(0.05 * SR))
    amp = np.convolve(amp, np.ones(win) / win, mode="same")
    peak = float(np.max(amp))
    if peak > 0:
        amp /= peak
    amp = floor + (1.0 - floor) * amp
    fade = int(0.02 * SR)
    if fade:
        amp[:fade] *= np.linspace(0, 1, fade, endpoint=False)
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


VERSIONS = [
    ("01_autocorr_glide060_tail1", E4_D5, False, 0.060, 1.0, "sine",
     "Autocorrelación + segmentación, cuantizada E4-D5, portamento 60 ms, última +1 s."),
    ("02_autocorr_glide100_tail2", E4_D5, False, 0.100, 2.0, "sine",
     "Autocorrelación + segmentación, cuantizada E4-D5, portamento 100 ms, última +2 s."),
    ("03_autocorr_glide150_tail3", E4_D5, False, 0.150, 3.0, "sine",
     "Autocorrelación + segmentación, cuantizada E4-D5, portamento 150 ms, última +3 s."),
    ("04_autocorr_glide100_tail2_vibrato", E4_D5, False, 0.100, 2.0, "vibrato",
     "Autocorrelación + segmentación, portamento 100 ms, última +2 s, vibrato."),
    ("05_autocorr_glide100_tail2_cont", E4_D5, True, 0.100, 2.0, "sine",
     "Autocorrelación + segmentación, continua 300-600, portamento 100 ms, última +2 s."),
    ("06_autocorr_glide100_tail2_chromatic", CHROMATIC, False, 0.100, 2.0, "sine",
     "Autocorrelación + segmentación, cromática 300-568, portamento 100 ms, última +2 s."),
    ("07_autocorr_glide100_tail2_c4e5", C4_E5, False, 0.100, 2.0, "sine",
     "Autocorrelación + segmentación, cuantizada C4-E5, portamento 100 ms, última +2 s."),
    ("08_autocorr_glide200_tail4", E4_D5, False, 0.200, 4.0, "sine",
     "Autocorrelación + segmentación, cuantizada E4-D5, portamento 200 ms, última +4 s."),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("whistle", nargs="?",
                        default="media/silbido_notas.mp4")
    parser.add_argument("--out", default="pruebas_notas")
    parser.add_argument("--video", default="media/video-theremin.mp4")
    parser.add_argument("--final",
                        default="finales/video-theremin-final.mp4")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    audio = load_audio(Path(args.whistle).expanduser())
    times, freqs, levels = track_autocorr(audio, 0.50)
    raw_notes = segment_notes(times, freqs, levels, gap=0.04, pitch_tol=0.4)
    print(f"whistle {len(audio) / SR:.1f} s, {len(raw_notes)} notes")

    rows = []
    for name, scale, continuous, glide, tail, timbre, description in VERSIONS:
        notes = [dict(note) for note in raw_notes]
        notes = map_notes(notes, scale, continuous)
        kwargs = {"glide": glide, "tail": tail, "floor": 0.55,
                  "vibrato": 0.0035, "harmonics": (0.05, 0.015),
                  "noise": 0.0}
        if timbre == "vibrato":
            kwargs["vibrato"] = 0.008
        rendered = render_notes(notes, **kwargs)
        wav = out / f"{name}.wav"
        write_wav(wav, rendered)
        rows.append((name, description, wav, notes))
        print(f"{name}: {len(rendered) / SR:.1f} s, {len(notes)} notas")

    lines = [
        "<!doctype html><meta charset='utf-8'>",
        "<title>Pruebas silbido_notas</title>",
        "<style>body{font-family:system-ui,sans-serif;max-width:980px;margin:2rem auto;"
        "background:#111;color:#eee}td{padding:.5rem;border-bottom:1px solid #333}"
        "audio{width:360px}small{color:#aaa}</style>",
        "<h1>Pruebas desde <code>silbido_notas.mp4</code></h1>",
        "<table><tr><th>#</th><th>Versión</th><th>Audio</th></tr>",
    ]
    for i, (name, description, wav, notes) in enumerate(rows, 1):
        lines.append(
            f"<tr><td>{i}</td><td>{html.escape(description)}<br>"
            f"<small>{len(notes)} notas · {name}</small></td>"
            f"<td><audio controls preload='none' src='{wav.name}'></audio></td></tr>"
        )
    lines.append("</table>")
    (out / "index.html").write_text("\n".join(lines), encoding="utf-8")

    try:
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

        async def labels():
            return await asyncio.gather(*[
                label(i, f"Versión {i}. {description}")
                for i, (_, description, _, _) in enumerate(rows, 1)
            ])

        label_wavs = asyncio.run(labels())
        with open(out / "concat.txt", "w", encoding="utf-8") as handle:
            for i, (_, _, wav, _) in enumerate(rows):
                handle.write(f"file '{label_wavs[i].resolve()}'\nfile '{wav.resolve()}'\n")
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
             "-f", "concat", "-safe", "0", "-i", str(out / "concat.txt"),
             "-ar", "48000", "-ac", "2", "-c:a", "libmp3lame", "-b:a", "192k",
             str(out / "audition.mp3")],
            check=True,
        )
    except Exception as exc:
        print(f"audition skipped: {exc}")

    best = out / f"{VERSIONS[2][0]}.wav"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-i", str(Path(args.video).expanduser()), "-i", str(best),
         "-filter_complex",
         "[0:v]crop=416:288:22:26,scale=1280:720:flags=lanczos,"
         "tpad=stop_mode=clone:stop_duration=3[v]",
         "-map", "[v]", "-map", "1:a:0", "-c:v", "libx264", "-crf", "18",
         "-preset", "medium", "-c:a", "aac", "-b:a", "192k", "-shortest",
         "-movflags", "+faststart", str(Path(args.final).expanduser())],
        check=True,
    )
    print(f"final: {args.final}")


if __name__ == "__main__":
    main()
