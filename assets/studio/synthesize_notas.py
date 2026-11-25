"""Synthesize the discrete-note whistle recording with the theremin engine."""

from __future__ import annotations

import argparse
import asyncio
import html
import subprocess
from pathlib import Path

import numpy as np

from synthesize_versions import (
    CHROMATIC,
    E4_D5,
    load_audio,
    map_pitch,
    quantize_notes,
    render,
    track_autocorr,
    track_yin,
    write_wav,
)

VERSIONS = [
    ("01_yin015_quant", "yin", 0.15, E4_D5, False,
     "YIN 0.15, cuantizada E4-D5."),
    ("02_yin010_quant", "yin", 0.10, E4_D5, False,
     "YIN 0.10, cuantizada E4-D5."),
    ("03_autocorr050_quant", "autocorr", 0.50, E4_D5, False,
     "Autocorrelación 0.50, cuantizada E4-D5."),
    ("04_yin015_quant_chromatic", "yin", 0.15, CHROMATIC, False,
     "YIN 0.15, cromática 300-568 Hz."),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("whistle", nargs="?",
                        default="media/silbido_notas.mp4")
    parser.add_argument("--out", default="versiones_notas")
    parser.add_argument("--video", default="media/video-theremin.mp4")
    parser.add_argument("--final",
                        default="finales/video-theremin-final.mp4")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    audio = load_audio(Path(args.whistle).expanduser())

    rows = []
    for name, method, threshold, notes, continuous, description in VERSIONS:
        tracker = track_yin if method == "yin" else track_autocorr
        times, freqs, levels = tracker(audio, threshold)
        pitch = map_pitch(freqs, notes, continuous)
        rendered = render(times, levels, pitch)
        wav = out / f"{name}.wav"
        write_wav(wav, rendered)
        note_seq, _, _ = quantize_notes(times, map_pitch(freqs, notes, False))
        rows.append((name, description, wav, note_seq))
        print(f"{name}: {len(rendered) / 48000:.1f} s, {len(note_seq)} notas")

    lines = [
        "<!doctype html><meta charset='utf-8'>",
        "<title>Versiones silbido_notas</title>",
        "<style>body{font-family:system-ui,sans-serif;max-width:980px;margin:2rem auto;"
        "background:#111;color:#eee}td{padding:.5rem;border-bottom:1px solid #333}"
        "audio{width:360px}small{color:#aaa}</style>",
        "<h1>Versiones desde <code>silbido_notas.mp4</code></h1>",
        "<table><tr><th>#</th><th>Versión</th><th>Audio</th></tr>",
    ]
    for i, (name, description, wav, note_seq) in enumerate(rows, 1):
        lines.append(
            f"<tr><td>{i}</td><td>{html.escape(description)}<br>"
            f"<small>{len(note_seq)} notas · {name}</small></td>"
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

    best = out / f"{VERSIONS[0][0]}.wav"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-i", str(Path(args.video).expanduser()), "-i", str(best),
         "-filter_complex",
         "[0:v]crop=416:288:22:26,scale=1280:720:flags=lanczos[v]",
         "-map", "[v]", "-map", "1:a:0", "-c:v", "libx264", "-crf", "18",
         "-preset", "medium", "-c:a", "aac", "-b:a", "192k", "-shortest",
         "-movflags", "+faststart", str(Path(args.final).expanduser())],
        check=True,
    )
    print(f"final: {args.final}")


if __name__ == "__main__":
    main()
