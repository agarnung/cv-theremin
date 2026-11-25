#!/usr/bin/env python3
"""Estudio local: instantes + espectrograma + síntesis WAV + montaje con vídeo.

Uso:
    .venv/bin/python tools/align_gui.py
    (o python3 tools/align_gui.py; se reejecuta solo con .venv si falta scipy)
Abre:
    http://127.0.0.1:8765
"""

from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import wave
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

_VENV = Path(__file__).resolve().parent.parent.parent / ".venv" / "bin" / "python"
try:
    import numpy as np
    from scipy.signal import butter, find_peaks, sosfilt
except Exception:
    if _VENV.exists() and Path(sys.executable) != _VENV:
        os.execv(str(_VENV), [str(_VENV), *sys.argv])
    raise SystemExit(
        "Faltan numpy/scipy. Ejecuta: .venv/bin/python tools/align_gui.py"
    )

STUDIO_DIR = Path(__file__).resolve().parent
MEDIA_DIR = STUDIO_DIR / "media"
DEFAULT_VIDEO = MEDIA_DIR / "video-theremin.mp4"
DEFAULT_WHISTLE = MEDIA_DIR / "silbido_notas.mp4"
DEFAULT_WHISTLE_FULL = MEDIA_DIR / "silbido.mp4"
DEFAULT_AUDIO_DIR = STUDIO_DIR / "pruebas_notas"
SYNTH_DIR = MEDIA_DIR
OUT_DIR = STUDIO_DIR / "finales"

SR = 48000
FRAME = 2048
HOP = 512
MIN_RMS = 0.0025
E4_D5 = np.array([329.63, 349.23, 392.00, 440.00, 493.88, 523.25, 587.33])
AUDIO_EXT = (".wav", ".mp3", ".m4a", ".flac", ".ogg")
VIDEO_EXT = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v")


def _stem(path: Path) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", path.stem)


def _hash(path: Path) -> str:
    return hashlib.md5(str(path).encode("utf-8")).hexdigest()[:10]


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "ffmpeg fallo")
    return proc


def audio_to_mono(path: Path) -> np.ndarray:
    tmp = Path(tempfile.gettempdir()) / f"studio_{_hash(path)}.wav"
    _run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR), str(tmp),
    ])
    with wave.open(str(tmp)) as handle:
        raw = handle.readframes(handle.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0


def reference_audio(path: Path) -> Path:
    path = path.expanduser()
    if path.suffix.lower() == ".wav":
        return path
    SYNTH_DIR.mkdir(parents=True, exist_ok=True)
    out = SYNTH_DIR / f"ref_{_stem(path)}.wav"
    if out.exists() and out.stat().st_mtime >= path.stat().st_mtime:
        return out
    _run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR), str(out),
    ])
    return out


def probe(path: Path) -> dict:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "format=duration:stream=codec_type,width,height,r_frame_rate",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    data = json.loads(proc.stdout or "{}")
    duration = float(data.get("format", {}).get("duration", 0.0) or 0.0)
    width = height = 0
    fps = 0.0
    has_audio = False
    for stream in data.get("streams", []):
        if stream.get("codec_type") == "video":
            width = int(stream.get("width", 0) or 0)
            height = int(stream.get("height", 0) or 0)
            rate = str(stream.get("r_frame_rate", "0/1"))
            try:
                num, den = rate.split("/")
                fps = float(num) / float(den or 1)
            except Exception:
                fps = 0.0
        if stream.get("codec_type") == "audio":
            has_audio = True
    return {"duration": duration, "width": width, "height": height,
            "fps": fps, "hasAudio": has_audio}


def compute_spectrogram(path: Path, fmin: float = 150.0, fmax: float = 1800.0,
                        width: int = 900, height: int = 200) -> dict:
    x = audio_to_mono(path)
    if len(x) < FRAME:
        x = np.pad(x, (0, FRAME - len(x)))
    n_frames = 1 + (len(x) - FRAME) // HOP
    freqs = np.fft.rfftfreq(FRAME, 1.0 / SR)
    row_freqs = fmin * (fmax / fmin) ** (
        (height - 1 - np.arange(height) + 0.5) / height
    )
    row_bins = np.searchsorted(freqs, row_freqs)
    row_bins = np.clip(row_bins, 1, len(freqs) - 2)
    t_edges = np.linspace(0, n_frames, width + 1).astype(int)
    t_edges = np.clip(t_edges, 0, n_frames)
    for i in range(1, len(t_edges)):
        t_edges[i] = max(t_edges[i], t_edges[i - 1] + 1)
    t_edges = np.clip(t_edges, 0, n_frames)
    out = np.zeros((height, width), dtype=np.float32)
    window = np.hanning(FRAME)
    for c in range(width):
        a = int(t_edges[c])
        b = max(a + 1, int(t_edges[c + 1]))
        spec = np.empty((b - a, len(freqs)), dtype=np.float32)
        for k, fi in enumerate(range(a, b)):
            start = fi * HOP
            seg = x[start:start + FRAME] * window
            spec[k] = np.abs(np.fft.rfft(seg))
        for r in range(height):
            lo = int(row_bins[r])
            hi = min(len(freqs) - 1, lo + 1)
            out[r, c] = spec[:, lo:hi + 1].max()
    db = 20.0 * np.log10(out + 1e-9)
    vmin = float(np.percentile(db, 25))
    vmax = float(np.percentile(db, 99.5))
    norm = np.clip((db - vmin) / max(vmax - vmin, 1e-9), 0.0, 1.0)
    data = (norm * 255.0).astype(np.uint8)
    t1 = (n_frames - 1) * HOP / SR + FRAME / SR
    return {"t0": 0.0, "t1": float(t1), "f0": float(fmin),
            "f1": float(fmax), "w": width, "h": height,
            "data": base64.b64encode(data.tobytes()).decode("ascii")}


def track_and_segment(audio: np.ndarray, threshold: float = 0.5,
                      gap: float = 0.04, pitch_tol: float = 0.4) -> list[dict]:
    sos = butter(4, [200, 1600], btype="bandpass", fs=SR, output="sos")
    y = sosfilt(sos, audio)
    lo, hi = int(SR / 1200), int(SR / 150)
    times: list[float] = []
    freqs: list[float] = []
    levels: list[float] = []
    for start in range(0, len(y) - FRAME, HOP):
        seg = y[start:start + FRAME] * np.hanning(FRAME)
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
    notes: list[dict] = []
    current = None
    for t, f, level in zip(times, freqs, levels):
        if current is None:
            current = {"f": [f], "start": t, "end": t}
            continue
        if (t - current["end"] <= gap and
                abs(12 * np.log2(f / np.median(current["f"]))) <= pitch_tol):
            current["f"].append(f)
            current["end"] = t
        else:
            notes.append(current)
            current = {"f": [f], "start": t, "end": t}
    if current is not None:
        notes.append(current)
    result: list[dict] = []
    for note in notes:
        if note["end"] - note["start"] < 0.05:
            continue
        pitch = float(np.median(note["f"]))
        result.append({
            "t": float(note["start"]),
            "d": float(note["end"] - note["start"]),
            "f": pitch,
            "src": pitch,
        })
    return result


def map_to_e4d5(notes: list[dict], mode: str = "quantize") -> list[dict]:
    if not notes or mode == "none":
        return notes
    src = np.array([float(note["src"]) for note in notes])
    if mode == "stretch":
        lo, hi = np.percentile(src, [5, 95])
        tlo, thi = float(E4_D5[0]), float(E4_D5[-1])
        if hi - lo < 1e-6:
            mapped = np.full(len(src), tlo)
        else:
            mapped = tlo * (thi / tlo) ** (
                (np.log(src) - np.log(lo)) / (np.log(hi) - np.log(lo))
            )
            mapped = np.clip(mapped, tlo, thi)
    else:
        mapped = src
    for note, freq in zip(notes, mapped):
        note["f"] = float(min(E4_D5, key=lambda n: abs(np.log(n) - np.log(freq))))
    return notes


def render_from_notes(notes: list[dict], glide: float = 0.10, tail: float = 2.0,
                      floor: float = 0.55, vibrato: float = 0.0035,
                      noise: float = 0.0) -> np.ndarray:
    if not notes:
        raise ValueError("no hay notas")
    notes = sorted(notes, key=lambda n: float(n["t"]))
    end = max(float(n["t"]) + float(n["d"]) for n in notes) + float(tail)
    grid = np.arange(0.0, end, 1.0 / SR)
    freq = np.zeros(len(grid))
    amp = np.zeros(len(grid))
    prev = float(notes[0]["f"])
    for i, note in enumerate(notes):
        start = int(float(note["t"]) * SR)
        stop = min(len(grid),
                   max(start + 1, int((float(note["t"]) + float(note["d"])) * SR)))
        n = stop - start
        if n <= 0:
            continue
        target = float(note["f"])
        glide_n = min(n, max(1, int(float(glide) * SR)))
        freq[start:start + glide_n] = np.geomspace(prev, target, glide_n)
        if glide_n < n:
            freq[start + glide_n:stop] = target
        next_start = (int(float(notes[i + 1]["t"]) * SR)
                      if i + 1 < len(notes) else stop)
        hold = min(len(grid), max(stop, next_start))
        freq[stop:hold] = target
        amp[start:hold] = 1.0
        prev = target
    last = notes[-1]
    stop = min(len(grid),
               int((float(last["t"]) + float(last["d"])) * SR))
    if stop < len(grid):
        freq[stop:] = float(last["f"])
        amp[stop:] = np.linspace(1.0, 0.0, len(grid) - stop, endpoint=True)
    win = max(1, int(0.05 * SR))
    amp = np.convolve(amp, np.ones(win) / win, mode="same")
    peak = float(np.max(amp))
    if peak > 0:
        amp /= peak
    amp = float(floor) + (1.0 - float(floor)) * amp
    fade = int(0.02 * SR)
    if fade:
        amp[:fade] *= np.linspace(0.0, 1.0, fade, endpoint=False)
    vib = 1.0 + float(vibrato) * np.sin(2 * np.pi * 5.2 * grid)
    phase = 2 * np.pi * np.cumsum(freq * vib) / SR
    out = np.sin(phase)
    for order, gain in enumerate((0.05, 0.015), start=2):
        out += gain * np.sin(order * phase)
    if noise > 0:
        rng = np.random.default_rng(7)
        breath = rng.normal(0.0, 1.0, len(grid))
        breath = sosfilt(
            butter(2, [200, 1500], btype="bandpass", fs=SR, output="sos"),
            breath,
        )
        breath /= max(float(np.max(np.abs(breath))), 1e-9)
        out += float(noise) * breath
    out *= amp
    for delay, gain in ((0.017, 0.18), (0.029, 0.13), (0.041, 0.09)):
        d = int(delay * SR)
        out[d:] += gain * out[:-d]
    peak = float(np.max(np.abs(out)))
    if peak > 0:
        out *= 0.89 / peak
    return out


def cleanup_synth(keep: int = 20) -> None:
    files = sorted(SYNTH_DIR.glob("theremin_*.wav"),
                   key=lambda p: p.stat().st_mtime)
    for path in files[:-keep]:
        try:
            path.unlink()
        except OSError:
            pass


def write_wav(path: Path, mono: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stereo = np.stack([mono, mono], axis=1)
    pcm = np.clip(stereo, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(SR)
        handle.writeframes(pcm.tobytes())


def render_one(video: Path, audio: Path, video_offset: float, audio_offset: float,
               duration: float, pad: float, crop: str, scale: str,
               out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / f"final_{_stem(audio)}_{time.strftime('%H%M%S')}.mp4"
    if pad > 0:
        video_filter = (
            f"[0:v]crop={crop},scale={scale}:flags=lanczos,"
            f"tpad=stop_mode=clone:stop_duration={pad}[v]"
        )
    else:
        video_filter = f"[0:v]crop={crop},scale={scale}:flags=lanczos[v]"
    _run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{video_offset:.3f}", "-i", str(video),
        "-ss", f"{audio_offset:.3f}", "-i", str(audio),
        "-t", f"{duration:.3f}",
        "-filter_complex", video_filter,
        "-map", "[v]", "-map", "1:a:0",
        "-c:v", "libx264", "-crf", "18", "-preset", "medium",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest", "-movflags", "+faststart", str(output),
    ])
    info = probe(output)
    return {"name": output.name, "path": str(output),
            "duration": info["duration"]}


def audio_files(directory: Path) -> list[dict]:
    directory = directory.expanduser()
    if not directory.is_dir():
        return []
    return [
        {"name": path.name, "path": str(path)}
        for path in sorted(directory.iterdir())
        if path.suffix.lower() in AUDIO_EXT
    ]


def video_files(directory: Path) -> list[dict]:
    directory = directory.expanduser()
    if not directory.is_dir():
        return []
    return [
        {"name": path.name, "path": str(path)}
        for path in sorted(directory.iterdir())
        if path.suffix.lower() in VIDEO_EXT
    ]


PAGE = r"""<!doctype html><meta charset="utf-8">
<title>Estudio theremin</title>
<style>
:root{--bg:#0b0e14;--bg2:#0f141c;--panel:#141a23;--panel2:#1a2230;--line:#26303d;--txt:#e6edf3;--mut:#8b98a9;--acc:#4dabf7;--acc2:#ffa94d;--ok:#51cf66}
*{box-sizing:border-box}
body{margin:0;background:radial-gradient(1100px 520px at 15% -10%,#122033 0%,var(--bg) 55%) fixed;color:var(--txt);font:14px/1.45 ui-sans-serif,system-ui,sans-serif}
header{display:flex;gap:1rem;align-items:center;padding:.7rem 1.1rem;border-bottom:1px solid var(--line);position:sticky;top:0;background:rgba(11,14,20,.93);backdrop-filter:blur(8px);z-index:10}
header h1{font-size:1rem;margin:0;font-weight:650}
header h1 span{color:var(--mut);font-weight:400}
header .sp{flex:1}
main{display:grid;grid-template-columns:minmax(330px,1fr) minmax(330px,1fr);gap:1rem;padding:1rem;max-width:1320px;margin:0 auto}
.card{background:linear-gradient(180deg,var(--panel2),var(--panel));border:1px solid var(--line);border-radius:14px;padding:1rem;box-shadow:0 10px 26px rgba(0,0,0,.22)}
.card h2{display:flex;align-items:center;gap:.55rem;font-size:.76rem;margin:0 0 .8rem;color:var(--mut);text-transform:uppercase;letter-spacing:.1em;font-weight:600}
.card h2 .n{display:inline-flex;align-items:center;justify-content:center;width:22px;height:22px;border-radius:50%;background:var(--acc);color:#06121f;font-size:.75rem;font-weight:800;letter-spacing:0}
label{display:block;font-size:.72rem;color:var(--mut);margin:.45rem 0 .15rem}
input[type=text],input[type=number],select{width:100%;padding:.42rem .5rem;background:#0a0e14;color:var(--txt);border:1px solid var(--line);border-radius:8px;outline:none}
input[type=text]:focus,input[type=number]:focus,select:focus{border-color:var(--acc)}
input[type=checkbox]{accent-color:var(--acc);vertical-align:middle;margin-right:.35rem}
button{padding:.45rem .75rem;margin:.15rem .2rem 0 0;background:#1d2633;color:var(--txt);border:1px solid var(--line);border-radius:8px;cursor:pointer;font-size:.8rem;transition:.15s}
button:hover{border-color:var(--acc);transform:translateY(-1px)}
button.pri{background:linear-gradient(180deg,#2f8fef,#1f6feb);border-color:#1f6feb;font-weight:600}
button.mini{padding:.12rem .32rem;font-size:.7rem;margin:0;border-radius:6px}
video{width:100%;background:#000;border-radius:10px;border:1px solid var(--line)}
canvas{width:100%;height:auto;display:block;border-radius:10px;background:#04060a;cursor:crosshair}
.row{display:flex;gap:.6rem;flex-wrap:wrap}
.row>*{flex:1;min-width:88px}
table{width:100%;border-collapse:collapse;font-size:.76rem}
th,td{padding:.22rem .25rem;border-bottom:1px solid var(--line);text-align:left}
th{color:var(--mut);font-weight:500}
tr.sel td{background:#17233a}
input[type=number]{padding:.18rem .25rem}
small{color:var(--mut)}
.tag{display:inline-block;padding:.12rem .5rem;border-radius:999px;background:#1d2633;border:1px solid var(--line);font-size:.7rem;color:var(--mut)}
.axes{font-size:.68rem;color:var(--mut)}
.legend{display:flex;align-items:center;gap:1rem;font-size:.72rem;color:var(--mut);margin:.25rem 0 .55rem;flex-wrap:wrap}
.tip{position:relative;cursor:help;border-bottom:1px dotted #3d4a5c}
.tip::after{content:attr(data-tip);position:absolute;left:0;top:135%;z-index:30;width:270px;padding:.5rem .65rem;background:#0a0e14;border:1px solid var(--acc);border-radius:8px;color:var(--txt);font-size:.72rem;line-height:1.45;box-shadow:0 12px 26px rgba(0,0,0,.5);opacity:0;pointer-events:none;transition:opacity .12s}
.tip:hover::after{opacity:1}
.help::after{left:auto;right:0}
.help{display:inline-flex;align-items:center;justify-content:center;width:18px;height:18px;border-radius:50%;background:#1d2633;border:1px solid var(--line);color:var(--mut);font-size:.72rem;margin-left:auto;border-bottom:1px solid var(--line)}
.sw{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:.3rem;vertical-align:middle}
.full{grid-column:1/-1}
.hint{font-size:.74rem;color:var(--mut);margin:.35rem 0;line-height:1.5}
a{color:#74c0fc}
.steps{display:flex;gap:.5rem;flex-wrap:wrap;margin:0;padding:0;list-style:none;grid-column:1/-1}
.step{display:flex;align-items:center;gap:.45rem;padding:.45rem .7rem;border:1px solid var(--line);border-radius:999px;background:#121821;color:var(--mut);font-size:.73rem;flex:1;min-width:160px}
.step b{display:inline-flex;align-items:center;justify-content:center;width:20px;height:20px;border-radius:50%;background:#243041;color:var(--txt);font-size:.72rem}
.step.on{border-color:var(--acc);background:#13253a;color:var(--txt)}
.step.on b{background:var(--acc);color:#06121f}
.tabs{display:flex;gap:.4rem;margin:.1rem 0 .6rem;flex-wrap:wrap}
.tab{background:#121821;border:1px solid var(--line);color:var(--mut);padding:.35rem .8rem;border-radius:999px;margin:0}
.tab.on{background:#13253a;border-color:var(--acc);color:var(--txt)}
.spec-wrap{max-width:1000px;margin:0 auto}
.progress{height:9px;background:#0a0e14;border:1px solid var(--line);border-radius:999px;overflow:hidden}
.progress>div{height:100%;width:0;background:linear-gradient(90deg,#2f8fef,#4dabf7);transition:width .06s linear}
.editor{background:#10161f;border:1px solid var(--line);border-radius:12px;padding:.7rem .85rem;margin:.2rem 0 .9rem}
.editor-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:.4rem;font-size:.8rem;color:var(--mut)}
.editor-head b{color:var(--txt)}
.ctl{display:flex;align-items:center;gap:.3rem;flex-wrap:wrap;margin:.32rem 0}
.ctl-label{width:86px;flex:none;font-size:.72rem;color:var(--mut)}
.ctl .val{display:inline-flex;align-items:center;justify-content:center;min-width:64px;padding:.34rem .5rem;border:1px solid var(--line);border-radius:8px;background:#0a0e14;font-variant-numeric:tabular-nums;font-size:.8rem;color:var(--txt)}
.ctl button{padding:.32rem .5rem;font-size:.74rem;margin:0}
.guide{display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));gap:.6rem}
.guide .g{background:#10161f;border:1px solid var(--line);border-radius:12px;padding:.65rem .75rem}
.guide .g b{color:var(--acc);font-size:.76rem}
.guide .g p{margin:.2rem 0 .45rem;font-size:.72rem;color:var(--mut);line-height:1.45}
</style>
<header>
<h1>Estudio theremin <span>· instantes, espectrograma y montaje</span></h1>
<span class="sp"></span>
<span class="tag" id="timeLabel">0.00 s</span>
<span class="tag" id="status">listo</span>
</header>
<main>
<ol class="steps" id="steps">
<li class="step on" data-step="1"><b>1</b><span>Carga la referencia</span></li>
<li class="step" data-step="2"><b>2</b><span>Detecta las notas</span></li>
<li class="step" data-step="3"><b>3</b><span>Ajusta los instantes</span></li>
<li class="step" data-step="4"><b>4</b><span>Genera el WAV</span></li>
<li class="step" data-step="5"><b>5</b><span>Monta el vídeo</span></li>
</ol>
<section class="card full">
<h2>Cómo usarlo · 5 pasos</h2>
<div class="guide">
<div class="g"><b>1 · Referencia</b><p>Por defecto uso el audio del propio vídeo. Si quieres la melodía del silbido, elige <i>Silbido</i> y el mapeo <i>Ajustar rango</i>.</p><button onclick="loadReference()" title="Extrae el audio de la referencia y calcula su espectrograma.">Cargar referencia</button></div>
<div class="g"><b>2 · Detectar</b><p>Saco las notas de la referencia. Aparecen como barras amarillas en el espectrograma.</p><button onclick="detect()" title="Saca las notas de la referencia y las pone como barras editables.">Detectar notas</button></div>
<div class="g"><b>3 · Ajustar</b><p>Clic derecho sobre una nota: agárrala, muévela y suéltala para colocarla. Clic derecho en un hueco: crea una nota al soltar. También «Colocar nota» + clic izquierdo, o los botones de tiempo/frecuencia/duración.</p></div>
<div class="g"><b>4 · Generar WAV</b><p>Previsualiza las notas al instante, ajusta y genera el WAV. Si marcas la casilla, se regenera al editar.</p><button onclick="previewNotes()" title="Escucha las notas al instante con Web Audio, sin generar el WAV.">Previsualizar</button> <button onclick="synth()">Generar WAV</button></div>
<div class="g"><b>5 · Montar vídeo</b><p>Ajusta los inicios de vídeo/audio hasta que las manos coincidan, y monta el MP4.</p><button class="pri" onclick="render()" title="Monta el vídeo con el audio elegido y los inicios ajustados.">Montar MP4</button></div>
</div>
</section>
<section class="card">
<h2><span class="n">1</span>Vídeo</h2>
<input id="videoPath" type="text" value="__VIDEO__">
<video id="video" controls preload="auto"></video>
<div class="row" style="margin-top:.5rem">
<div><label>Inicio del vídeo (s)</label><input id="videoOffset" type="number" step="0.01" value="0" oninput="updateDuration()"></div>
<div><label>Inicio del audio (s)</label><input id="audioOffset" type="number" step="0.01" value="0"></div>
<div><label>Extender vídeo (s)</label><input id="pad" type="number" step="0.25" value="3" oninput="updateDuration()"></div>
</div>
<div class="row" style="margin-top:.4rem">
<button class="pri" onclick="playSynced()">Reproducir vídeo + audio</button>
<button onclick="pauseAll()">Pausa</button>
<button onclick="loadVideo()">Cargar vídeo</button>
</div>
<div class="row">
<button onclick="nudge('videoOffset',-0.01)" data-hold>vídeo −10 ms</button>
<button onclick="nudge('videoOffset',0.01)" data-hold>vídeo +10 ms</button>
<button onclick="nudge('audioOffset',-0.01)" data-hold>audio −10 ms</button>
<button onclick="nudge('audioOffset',0.01)" data-hold>audio +10 ms</button>
</div>
<p class="hint">Ajusta los inicios hasta que las notas del theremin coincidan con las manos.</p>
</section>

<section class="card">
<h2><span class="n">2</span>Referencia</h2>
<label>Fuente del espectrograma</label>
<select id="refSelect" title="Elige el audio de referencia: audio del vídeo, silbido notas, silbido completo o un WAV."></select>
<div class="row" style="margin-top:.4rem">
<button onclick="loadReference()" title="Extrae el audio de la referencia y calcula su espectrograma.">Cargar referencia</button>
<button onclick="detect()" title="Saca las notas de la referencia y las pone como barras editables.">Detectar notas</button>
</div>
<label style="margin-top:.5rem">Mapeo de notas</label>
<select id="mapMode" title="Cómo convertir el tono de la referencia a las notas del theremin.">
<option value="quantize" selected>Cuantizar a E4–D5 (mantiene el tono)</option>
<option value="stretch">Ajustar rango a E4–D5 (silbido)</option>
<option value="none">Sin mapear (tono original)</option>
</select>
<label><input id="autoSynth" type="checkbox"> Generar WAV al editar</label>
<label><input id="snap" type="checkbox"> Ajustar a rejilla de 50 ms</label>
<label><input id="autoDetect" type="checkbox" checked> Detectar al cargar referencia</label>
<label style="margin-top:.6rem">Referencia</label>
<audio id="refAudio" controls preload="auto" style="width:100%"></audio>
<label style="margin-top:.4rem">WAV generado</label>
<audio id="genAudio" controls preload="auto" style="width:100%"></audio>
<div class="row" style="margin-top:.4rem">
<button onclick="playRef()" title="Reproduce el audio de referencia.">Oír referencia</button>
<button onclick="playGen()" title="Reproduce el WAV generado por el theremin.">Oír generado</button>
</div>
<p class="hint" id="refName">—</p>
<p class="hint" id="genName">—</p>
</section>

<section class="card full">
<h2><span class="n">3</span>Ajusta los instantes</h2>
<div class="tabs">
<button class="tab on" data-tab="ref" title="Espectrograma del audio de referencia.">Referencia</button>
<button class="tab" data-tab="gen" title="Espectrograma del WAV generado por el theremin.">Generado</button>
<button class="tab" data-tab="overlay" title="Los dos espectrogramas superpuestos para comparar.">Superposición</button>
</div>
<div class="tabs">
<button class="tab mode on" data-mode="move" onclick="setMode('move')" title="Clic izquierdo sobre una nota: seleccionarla y arrastrarla. Clic derecho: agarrar y soltar para colocarla.">Mover</button>
<button class="tab mode" data-mode="add" onclick="setMode('add')" title="Clic izquierdo en el espectrograma: crear una nota en ese punto.">Colocar nota</button>
</div>
<div class="legend">
<span class="tip" data-tip="Espectrograma del audio de referencia: el vídeo original o el silbido que cargues."><span class="sw" style="background:#00beff"></span>referencia</span>
<span class="tip" data-tip="Espectrograma del WAV generado por el theremin a partir de las notas de la tabla."><span class="sw" style="background:#ff9628"></span>generado</span>
<span class="tip" data-tip="Barras amarillas: cada nota del theremin. Arrástralas o usa los botones para cambiar inicio, frecuencia y duración."><span class="sw" style="background:#ffd166"></span>instantes</span>
<span class="tip" data-tip="Líneas verdes: frecuencia original de la nota en la referencia, antes del mapeo. Solo salen si difiere de la frecuencia destino."><span class="sw" style="background:#7ee787"></span>fuente</span>
<label style="margin:0;color:var(--mut);font-size:.72rem" title="Muestra u oculta las líneas verdes de la fuente."><input id="showSource" type="checkbox" checked onchange="redraw()"> ver fuente</label>
<span class="tip help" data-tip="Referencia: audio del vídeo o del silbido. Generado: WAV del theremin. Instantes: notas editables (amarillo = destino; verde = tono original). Arrastra o usa los botones para ajustar.">?</span>
</div>
<label id="axisLabel" class="axes">Referencia · sin datos</label>
<div class="spec-wrap"><canvas id="specCanvas" title="Cada barra amarilla es una nota. Clic derecho para agarrar/mover/soltar; clic derecho en un hueco para crear; botones de abajo para ajustar."></canvas></div>
<p class="hint">Clic derecho sobre una nota: agarrar; mueve y suelta para colocarla. Clic derecho en un hueco: crear nota al soltar. «Colocar nota» + clic izquierdo también crea. «Mover» + clic izquierdo arrastra.</p>
</section>

<section class="card full">
<h2><span class="n">4</span>Genera el WAV</h2>
<div class="row">
<button onclick="addNote()" title="Añade una nota en el tiempo actual del cursor.">Añadir nota</button>
<button onclick="deleteSelected()" title="Borra la nota seleccionada.">Borrar seleccionada</button>
<button onclick="clearNotes()" title="Borra todas las notas.">Vaciar</button>
<button onclick="quantizeTimes()" title="Ajusta los inicios y duraciones a múltiplos de 50 ms.">Rejilla 50 ms</button>
<button onclick="previewNotes()" title="Escucha las notas al instante con Web Audio, sin generar el WAV.">Previsualizar</button>
<button onclick="stopPreview()" title="Detiene la previsualización.">Parar</button>
<button class="pri" onclick="synth()" title="Genera el WAV del theremin con las notas actuales.">Generar WAV</button>
<button onclick="cancelSynth()" title="Cancela la generación en curso.">Cancelar</button>
</div>
<div class="row" style="align-items:center;margin-top:.4rem">
<div style="flex:3;min-width:200px"><div class="progress"><div id="previewFill"></div></div></div>
<div style="flex:1;text-align:right;min-width:110px"><span class="axes" id="previewLabel">—</span></div>
</div>
<div class="row" style="margin-top:.4rem">
<div><label>Glide (s)</label><input id="glide" type="number" step="0.01" value="0.10"></div>
<div><label>Cola última nota (s)</label><input id="tail" type="number" step="0.25" value="2"></div>
<div><label>Floor</label><input id="floor" type="number" step="0.05" value="0.55"></div>
<div><label>Vibrato</label><input id="vibrato" type="number" step="0.001" value="0.0035"></div>
<div><label>Soplo</label><input id="noise" type="number" step="0.005" value="0"></div>
</div>
<div class="editor">
<div class="editor-head">
<span>Nota seleccionada <b id="selLabel">—</b></span>
<span>
<button class="mini" onclick="selectPrev()">◀</button>
<button class="mini" onclick="selectNext()">▶</button>
</span>
</div>
<div class="ctl">
<span class="ctl-label">Tiempo</span>
<button onclick="nudgeSelected('t',-1)" data-hold>−1 s</button>
<button onclick="nudgeSelected('t',-0.1)" data-hold>−0.1</button>
<button onclick="nudgeSelected('t',-0.01)" data-hold>−10 ms</button>
<span class="val" id="selT">—</span>
<button onclick="nudgeSelected('t',0.01)" data-hold>+10 ms</button>
<button onclick="nudgeSelected('t',0.1)" data-hold>+0.1</button>
<button onclick="nudgeSelected('t',1)" data-hold>+1 s</button>
</div>
<div class="ctl">
<span class="ctl-label">Frecuencia</span>
<button onclick="semitone(-12)" data-hold title="Baja una octava (mantén para repetir).">−oct</button>
<button onclick="semitone(-1)" data-hold title="Baja un semitono (mantén para repetir).">−1 st</button>
<button onclick="nudgeSelected('f',-10)" data-hold title="Baja 10 Hz (mantén para repetir).">−10 Hz</button>
<span class="val" id="selF">—</span>
<button onclick="nudgeSelected('f',10)" data-hold title="Sube 10 Hz (mantén para repetir).">+10 Hz</button>
<button onclick="semitone(1)" data-hold title="Sube un semitono (mantén para repetir).">+1 st</button>
<button onclick="semitone(12)" data-hold title="Sube una octava (mantén para repetir).">+oct</button>
</div>
<div class="ctl">
<span class="ctl-label">Duración</span>
<button onclick="nudgeSelected('d',-0.1)" data-hold>−0.1</button>
<button onclick="nudgeSelected('d',-0.01)" data-hold>−10 ms</button>
<span class="val" id="selD">—</span>
<button onclick="nudgeSelected('d',0.01)" data-hold>+10 ms</button>
<button onclick="nudgeSelected('d',0.1)" data-hold>+0.1</button>
</div>
<div class="ctl">
<span class="ctl-label">Cursor</span>
<button onclick="setStartAtCursor()">Inicio = cursor</button>
<button onclick="setEndAtCursor()">Fin = cursor</button>
<button onclick="seekToNote()">Ir a la nota</button>
<button onclick="duplicateNote()">Duplicar</button>
<button onclick="alignSelectedToSource()">A la fuente</button>
</div>
</div>
<div class="editor">
<div class="editor-head">
<span>Todas las notas <b id="allLabel">—</b></span>
<span class="axes" id="allRange">—</span>
</div>
<div class="ctl">
<span class="ctl-label" title="Mueve la frecuencia de TODAS las notas a la vez.">Frecuencia</span>
<button onclick="transposeAllSt(-12)" data-hold title="Baja todas una octava (mantén para repetir).">−oct</button>
<button onclick="transposeAllSt(-1)" data-hold title="Baja todas un semitono (mantén para repetir).">−1 st</button>
<button onclick="transposeAllHz(-10)" data-hold title="Baja todas 10 Hz (mantén para repetir).">−10 Hz</button>
<button onclick="transposeAllHz(10)" data-hold title="Sube todas 10 Hz (mantén para repetir).">+10 Hz</button>
<button onclick="transposeAllSt(1)" data-hold title="Sube todas un semitono (mantén para repetir).">+1 st</button>
<button onclick="transposeAllSt(12)" data-hold title="Sube todas una octava (mantén para repetir).">+oct</button>
</div>
<div class="ctl">
<span class="ctl-label">Escala</span>
<button onclick="quantizeAllE4D5()" title="Lleva cada nota a la nota más cercana de E4–D5.">Cuantizar E4–D5</button>
<button onclick="stretchAllE4D5()" title="Reparte el rango actual de frecuencias entre E4 y D5.">Repartir E4–D5</button>
<button onclick="alignAllToSource()" title="Pone la frecuencia de todas las amarillas en la de las verdes (fuente original).">Ajustar a fuente</button>
<button onclick="undoGlobal()" title="Revierte el último cambio global o la última detección.">Deshacer cambio</button>
</div>
</div>
<table id="noteTable"></table>
<div class="row" style="margin-top:.5rem">
<button onclick="saveProject()">Guardar proyecto</button>
<label class="hint" style="display:inline">Cargar proyecto <input type="file" accept=".json" onchange="loadProject(this.files[0])"></label>
</div>
</section>

<section class="card full">
<h2><span class="n">5</span>Monta el vídeo</h2>
<div class="row">
<div><label>Audio a montar</label><select id="audioChoice"><option value="gen" selected>Generado (theremin)</option><option value="ref">Referencia</option></select></div>
<div><label>Duración de salida (s)</label><input id="duration" type="number" step="0.05" value="20.8"></div>
</div>
<div class="row">
<div><label>Crop</label><input id="crop" type="text" value="416:288:22:26"></div>
<div><label>Salida</label><input id="scale" type="text" value="1280:720"></div>
</div>
<p class="hint">Espacio: reproducir/pausar · ←/→: audio ±10 ms · ↑/↓: vídeo ±10 ms · «ir»: saltar a la nota.</p>
<div class="row">
<button class="pri" onclick="render()" title="Monta el vídeo con el audio elegido y los inicios ajustados.">Montar MP4</button>
</div>
<div id="results"></div>
</section>
</main>
<script>
const $ = id => document.getElementById(id);
const enc = p => '/media?path=' + encodeURIComponent(p);
const fmt = v => (+v).toFixed(2);
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

window.onerror = (m) => {
  const el = document.getElementById('status');
  if (el) el.textContent = 'JS: ' + m;
};
window.addEventListener('unhandledrejection', e => {
  const el = document.getElementById('status');
  if (el) el.textContent = 'JS: ' + ((e.reason && e.reason.message) || e.reason);
});

let videoPath = $('videoPath').value;
let refPath = null, refSpec = null, refIsVideo = false;
let genPath = null, genSpec = null;
let notes = [], selected = -1;
let base = null, tab = 'ref';
let synthTimer = null, synthBusy = false, synthPending = false, synthController = null;
let previewCtx = null, previewTimer = null, previewTicker = null, previewStart = 0, previewDuration = 0, previewTime = 0;
let drag = null, pendingAdd = null, editMode = 'move', lastActive = 'gen', lastRefTime = 0;
let globalHistory = [];
const E4D5 = [329.63, 349.23, 392.00, 440.00, 493.88, 523.25, 587.33];

function genShift(){
  return refIsVideo ? (+$('videoOffset').value - +$('audioOffset').value) : 0;
}
function tToX(spec, t){ return (t - spec.t0) / (spec.t1 - spec.t0) * spec.w; }
function fToY(spec, f){ return (1 - Math.log(f / spec.f0) / Math.log(spec.f1 / spec.f0)) * spec.h; }
function xToT(spec, x){ return spec.t0 + x / spec.w * (spec.t1 - spec.t0); }
function yToF(spec, y){ return spec.f0 * Math.pow(spec.f1 / spec.f0, 1 - y / spec.h); }

function specCanvas(spec, kind){
  const c = document.createElement('canvas');
  c.width = spec.w; c.height = spec.h;
  const ctx = c.getContext('2d');
  const img = ctx.createImageData(spec.w, spec.h);
  const raw = atob(spec.data);
  const base = kind === 'ref' ? [0, 190, 255] : [255, 150, 40];
  for (let i = 0; i < spec.w * spec.h; i++){
    const v = raw.charCodeAt(i) / 255;
    const j = i * 4;
    img.data[j] = base[0] * v;
    img.data[j + 1] = base[1] * v;
    img.data[j + 2] = base[2] * v;
    img.data[j + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return c;
}

function drawAxes(ctx, spec){
  ctx.save();
  ctx.strokeStyle = 'rgba(255,255,255,.12)';
  ctx.fillStyle = 'rgba(230,237,243,.7)';
  ctx.font = '10px monospace';
  ctx.lineWidth = 1;
  for (let t = Math.ceil(spec.t0); t <= Math.floor(spec.t1); t += 2){
    const x = tToX(spec, t);
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, spec.h); ctx.stroke();
    ctx.fillText(t + 's', x + 2, spec.h - 4);
  }
  for (const f of [150, 220, 330, 440, 550, 660, 880, 1100, 1500]){
    if (f < spec.f0 || f > spec.f1) continue;
    const y = fToY(spec, f);
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(spec.w, y); ctx.stroke();
    ctx.fillText(f + 'Hz', 3, clamp(y - 2, 10, spec.h - 4));
  }
  ctx.restore();
}

function drawNoteBars(ctx, spec, kind){
  for (let i = 0; i < notes.length; i++){
    const n = notes[i];
    const shift = kind === 'gen' ? 0 : genShift();
    const x1 = tToX(spec, n.t + shift);
    const x2 = tToX(spec, n.t + n.d + shift);
    if (x2 < 0 || x1 > spec.w) continue;
    const y = fToY(spec, n.f);
    const w = Math.max(3, x2 - x1);
    ctx.save();
    if (kind !== 'gen' && $('showSource').checked && n.src && Math.abs(n.src - n.f) > 1){
      const ys = fToY(spec, n.src);
      ctx.strokeStyle = '#7ee787';
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(x1, ys); ctx.lineTo(x2, ys); ctx.stroke();
    }
    ctx.strokeStyle = i === selected ? '#ffffff' : '#ffd166';
    ctx.fillStyle = i === selected ? 'rgba(255,255,255,.35)' : 'rgba(255,209,102,.22)';
    ctx.lineWidth = i === selected ? 2 : 1;
    ctx.fillRect(x1, y - 6, w, 12);
    ctx.strokeRect(x1, y - 6, w, 12);
    if (w > 28 || i === selected){
      ctx.fillStyle = '#ffd166';
      ctx.font = '11px monospace';
      ctx.fillText(Math.round(n.f) + 'Hz', x1 + 2, y - 9);
    }
    ctx.restore();
  }
}

function buildBase(kind){
  if ((kind === 'ref' || kind === 'overlay') && !refSpec) return null;
  if ((kind === 'gen' || kind === 'overlay') && !genSpec) return null;
  const spec = kind === 'gen' ? genSpec : refSpec;
  const c = document.createElement('canvas');
  c.width = spec.w; c.height = spec.h;
  const ctx = c.getContext('2d');
  if (kind === 'ref'){
    ctx.drawImage(specCanvas(refSpec, 'ref'), 0, 0);
    drawNoteBars(ctx, refSpec, 'ref');
  } else if (kind === 'gen'){
    ctx.drawImage(specCanvas(genSpec, 'gen'), 0, 0);
    drawNoteBars(ctx, genSpec, 'gen');
  } else {
    ctx.globalAlpha = 0.75;
    ctx.drawImage(specCanvas(refSpec, 'ref'), 0, 0);
    ctx.globalCompositeOperation = 'lighter';
    const genW = (genSpec.t1 - genSpec.t0) / (refSpec.t1 - refSpec.t0) * refSpec.w;
    const dx = genShift() / (refSpec.t1 - refSpec.t0) * refSpec.w;
    ctx.drawImage(specCanvas(genSpec, 'gen'), dx, 0, genW, refSpec.h);
    ctx.globalCompositeOperation = 'source-over';
    ctx.globalAlpha = 1;
    drawNoteBars(ctx, refSpec, 'ref');
  }
  drawAxes(ctx, spec);
  return c;
}

function activeKind(){ return tab === 'gen' ? 'gen' : 'ref'; }
function activeSpec(){ return tab === 'gen' ? genSpec : refSpec; }

function redraw(){
  const kind = activeKind();
  const spec = activeSpec();
  base = buildBase(kind);
  const c = $('specCanvas');
  if (c && base){
    if (c.width !== base.width || c.height !== base.height){
      c.width = base.width;
      c.height = base.height;
    }
  } else if (c && !base){
    if (c.width !== 900 || c.height !== 200){ c.width = 900; c.height = 200; }
    const ctx = c.getContext('2d');
    ctx.fillStyle = '#04060a';
    ctx.fillRect(0, 0, c.width, c.height);
    ctx.fillStyle = 'rgba(139,152,169,.85)';
    ctx.font = '14px monospace';
    ctx.fillText('Sin datos todavía', 16, 28);
  }
  const names = {ref: 'Referencia', gen: 'Generado', overlay: 'Superposición'};
  $('axisLabel').textContent = spec
    ? names[tab] + ' · ' + fmt(spec.t0) + '–' + fmt(spec.t1) + ' s · ' + Math.round(spec.f0) + '–' + Math.round(spec.f1) + ' Hz'
    : names[tab] + ' · sin datos';
}

function switchTab(name){
  tab = name;
  document.querySelectorAll('.tab').forEach(b => b.classList.toggle('on', b.dataset.tab === name));
  try { history.replaceState(null, '', '#' + name); } catch (err) {}
  redraw();
}

function bindTabs(){
  document.querySelectorAll('.tab').forEach(b => {
    b.onclick = () => switchTab(b.dataset.tab);
  });
}

function updateSteps(step){
  document.querySelectorAll('.step').forEach(el => {
    el.classList.toggle('on', +el.dataset.step <= step);
  });
}

function times(){
  if (previewCtx){
    const genTime = Math.min(previewTime, previewDuration);
    const refTime = genTime + genShift();
    lastRefTime = refTime;
    return {refTime, genTime};
  }
  let genT = null, refT = null;
  if (genAudio.src && !genAudio.paused) genT = genAudio.currentTime;
  if (refAudio.src && !refAudio.paused) refT = refAudio.currentTime;
  if (genT === null && refT === null){
    if (lastActive === 'ref' && refAudio.src) refT = refAudio.currentTime;
    else if (genAudio.src) genT = genAudio.currentTime;
    else if (refAudio.src) refT = refAudio.currentTime;
  }
  const refTime = genT !== null ? genT + genShift() : (refT !== null ? refT : lastRefTime);
  const genTime = genT !== null ? genT : (refT !== null ? refT - genShift() : lastRefTime);
  lastRefTime = refTime;
  return {refTime, genTime};
}

function paint(){
  const t = times();
  const c = $('specCanvas');
  const spec = activeSpec();
  const kind = activeKind();
  if (c && base && spec){
    const ctx = c.getContext('2d');
    ctx.drawImage(base, 0, 0);
    const time = kind === 'gen' ? t.genTime : t.refTime;
    const x = tToX(spec, time);
    if (x >= 0 && x <= spec.w){
      ctx.save();
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, spec.h); ctx.stroke();
      ctx.restore();
    }
    if (pendingAdd){
      ctx.save();
      ctx.strokeStyle = '#ffffff';
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.arc(pendingAdd.x, pendingAdd.y, 6, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }
  }
  $('timeLabel').textContent = fmt(t.refTime) + ' s';
  requestAnimationFrame(paint);
}

function canvasPos(c, e){
  const rect = c.getBoundingClientRect();
  return {
    x: (e.clientX - rect.left) * c.width / rect.width,
    y: (e.clientY - rect.top) * c.height / rect.height
  };
}

function findNote(spec, kind, x, y){
  const shift = kind === 'gen' ? 0 : genShift();
  for (let i = notes.length - 1; i >= 0; i--){
    const n = notes[i];
    const x1 = tToX(spec, n.t + shift);
    const x2 = tToX(spec, n.t + n.d + shift);
    const yy = fToY(spec, n.f);
    if (x >= x1 - 6 && x <= x2 + 6 && Math.abs(y - yy) <= 10){
      return {i, edge: x >= x2 - 8};
    }
  }
  return null;
}

function setMode(mode){
  editMode = mode;
  document.querySelectorAll('.mode').forEach(b => b.classList.toggle('on', b.dataset.mode === mode));
}

function bindHoldButtons(){
  document.querySelectorAll('button[data-hold]').forEach(b => {
    if (b.dataset.holdBound) return;
    b.dataset.holdBound = '1';
    const action = b.onclick;
    if (!action) return;
    b.onclick = null;
    let delay = null, ticker = null;
    const stop = () => {
      if (delay){ clearTimeout(delay); delay = null; }
      if (ticker){ clearInterval(ticker); ticker = null; }
    };
    b.addEventListener('pointerdown', e => {
      if (e.button !== 0) return;
      e.preventDefault();
      try { b.setPointerCapture(e.pointerId); } catch (err) {}
      action.call(b, e);
      delay = setTimeout(() => {
        ticker = setInterval(() => action.call(b, e), 90);
      }, 380);
    });
    b.addEventListener('pointerup', stop);
    b.addEventListener('pointercancel', stop);
    b.addEventListener('pointerleave', stop);
    window.addEventListener('pointerup', stop);
  });
}

function addNoteAt(kind, spec, x, y){
  const shift = kind === 'gen' ? 0 : genShift();
  const t = Math.max(0, xToT(spec, x) - shift);
  const f = clamp(yToF(spec, y), spec.f0, spec.f1);
  notes.push({t, f, d: 0.2, src: f});
  selected = notes.length - 1;
  renderTable(); redraw(); scheduleSynth();
}

function bindCanvas(id){
  const c = $(id);
  c.addEventListener('contextmenu', e => e.preventDefault());
  c.addEventListener('mousedown', e => {
    const kind = activeKind();
    const spec = activeSpec();
    if (!spec) return;
    const p = canvasPos(c, e);
    const hit = findNote(spec, kind, p.x, p.y);
    if (e.button === 2){
      if (hit){
        selected = hit.i;
        drag = {
          kind, edge: hit.edge, startX: p.x, startY: p.y,
          t0: notes[hit.i].t, f0: notes[hit.i].f, d0: notes[hit.i].d
        };
        renderTable(); redraw();
      } else {
        pendingAdd = {kind, x: p.x, y: p.y};
      }
      return;
    }
    if (editMode === 'add'){
      addNoteAt(kind, spec, p.x, p.y);
      return;
    }
    if (hit){
      selected = hit.i;
      drag = {
        kind, edge: hit.edge, startX: p.x, startY: p.y,
        t0: notes[hit.i].t, f0: notes[hit.i].f, d0: notes[hit.i].d
      };
      renderTable(); redraw();
    }
  });
  c.addEventListener('mousemove', e => {
    const p = canvasPos(c, e);
    if (pendingAdd){
      pendingAdd.x = p.x;
      pendingAdd.y = p.y;
      return;
    }
    if (!drag) return;
    const spec = activeSpec();
    const n = notes[selected];
    if (!n) return;
    const dt = (p.x - drag.startX) / spec.w * (spec.t1 - spec.t0);
    const df = yToF(spec, p.y) - yToF(spec, drag.startY);
    if (drag.edge){
      n.d = Math.max(0.05, drag.d0 + dt);
    } else {
      let nt = drag.t0 + dt;
      if ($('snap').checked) nt = Math.round(nt / 0.05) * 0.05;
      n.t = Math.max(0, nt);
      n.f = clamp(drag.f0 + df, spec.f0, spec.f1);
    }
    renderTable(); redraw();
  });
  window.addEventListener('mouseup', () => {
    if (pendingAdd){
      const add = pendingAdd;
      pendingAdd = null;
      const spec = add.kind === 'gen' ? genSpec : refSpec;
      if (spec) addNoteAt(add.kind, spec, add.x, add.y);
      return;
    }
    if (drag){ drag = null; scheduleSynth(); }
  });
  c.addEventListener('dblclick', e => {
    if (editMode === 'add') return;
    const kind = activeKind();
    const spec = activeSpec();
    if (!spec) return;
    const p = canvasPos(c, e);
    if (findNote(spec, kind, p.x, p.y)) return;
    addNoteAt(kind, spec, p.x, p.y);
  });
}

function renderTable(){
  const t = $('noteTable');
  t.innerHTML = '<tr><th>#</th><th>inicio (s)</th><th>freq (Hz)</th><th>dur (s)</th><th>fuente (Hz)</th><th></th></tr>';
  notes.forEach((n, i) => {
    const tr = document.createElement('tr');
    if (i === selected) tr.className = 'sel';
    tr.innerHTML = '<td>' + (i + 1) + '</td>' +
      '<td><input type="number" step="0.01" value="' + (+n.t).toFixed(2) + '" data-i="' + i + '" data-k="t"></td>' +
      '<td><input type="number" step="0.1" value="' + (+n.f).toFixed(1) + '" data-i="' + i + '" data-k="f"></td>' +
      '<td><input type="number" step="0.01" value="' + (+n.d).toFixed(2) + '" data-i="' + i + '" data-k="d"></td>' +
      '<td>' + Math.round(n.src || n.f) + '</td>' +
      '<td><button class="mini" data-seek="' + i + '">ir</button><button class="mini" data-sel="' + i + '">sel</button><button class="mini" data-del="' + i + '">x</button></td>';
    t.appendChild(tr);
  });
  t.querySelectorAll('input').forEach(inp => {
    inp.oninput = () => {
      const i = +inp.dataset.i, k = inp.dataset.k;
      notes[i][k] = +inp.value;
      selected = i;
      redraw();
      scheduleSynth();
    };
  });
  t.querySelectorAll('[data-seek]').forEach(b => {
    b.onclick = () => {
      const n = notes[+b.dataset.seek];
      if (!n) return;
      pauseAll();
      if (genAudio.src){ lastActive = 'gen'; genAudio.currentTime = Math.max(0, n.t); }
      else if (refAudio.src){ lastActive = 'ref'; refAudio.currentTime = Math.max(0, n.t + genShift()); }
      if (refIsVideo){ $('video').currentTime = Math.max(0, +$('videoOffset').value + (n.t - +$('audioOffset').value)); }
      redraw();
    };
  });
  t.querySelectorAll('[data-sel]').forEach(b => {
    b.onclick = () => { selected = +b.dataset.sel; renderTable(); redraw(); };
  });
  t.querySelectorAll('[data-del]').forEach(b => {
    b.onclick = () => { notes.splice(+b.dataset.del, 1); selected = -1; renderTable(); redraw(); scheduleSynth(); };
  });
  renderEditor();
}

function scheduleSynth(){
  if (!$('autoSynth').checked) return;
  clearTimeout(synthTimer);
  synthTimer = setTimeout(synth, 700);
}

function stopPreview(){
  if (previewTimer){ clearTimeout(previewTimer); previewTimer = null; }
  if (previewTicker){ clearInterval(previewTicker); previewTicker = null; }
  if (previewCtx){
    try { previewCtx.close(); } catch (err) {}
    previewCtx = null;
  }
  previewTime = 0;
  const fill = $('previewFill');
  if (fill) fill.style.width = '0%';
  const label = $('previewLabel');
  if (label) label.textContent = '—';
}

function previewNotes(){
  stopPreview();
  if (!notes.length){ $('status').textContent = 'No hay notas.'; return; }
  const sorted = [...notes].sort((a, b) => a.t - b.t);
  const Ctx = window.AudioContext || window.webkitAudioContext;
  const ctx = new Ctx();
  previewCtx = ctx;
  if (ctx.state === 'suspended') ctx.resume();
  const master = ctx.createGain();
  master.gain.value = 0.22;
  master.connect(ctx.destination);
  const real = new Float32Array([0, 0, 0, 0]);
  const imag = new Float32Array([0, 1, 0.05, 0.015]);
  const wave = ctx.createPeriodicWave(real, imag, {disableNormalization: false});
  const t0 = ctx.currentTime + 0.08;
  const tail = +$('tail').value;
  const glide = +$('glide').value;
  const vibrato = +$('vibrato').value;
  const end = Math.max(...sorted.map(n => n.t + n.d)) + tail;
  let prev = sorted[0].f;
  for (let i = 0; i < sorted.length; i++){
    const n = sorted[i];
    const start = t0 + Math.max(0, n.t);
    const stop = t0 + Math.max(0.02, n.t + n.d);
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.setPeriodicWave(wave);
    const gl = Math.max(0.001, Math.min(glide, n.d));
    osc.frequency.setValueAtTime(Math.max(1, prev), start);
    osc.frequency.exponentialRampToValueAtTime(Math.max(1, n.f), start + gl);
    if (vibrato > 0){
      const lfo = ctx.createOscillator();
      const depth = ctx.createGain();
      lfo.frequency.value = 5.2;
      depth.gain.value = n.f * vibrato;
      lfo.connect(depth);
      depth.connect(osc.frequency);
      lfo.start(start);
      lfo.stop(stop + 0.2);
    }
    gain.gain.setValueAtTime(0.0001, start);
    gain.gain.exponentialRampToValueAtTime(0.9, start + 0.02);
    gain.gain.setValueAtTime(0.9, Math.max(start + 0.03, stop));
    gain.gain.exponentialRampToValueAtTime(0.0001, stop + 0.12);
    osc.connect(gain);
    gain.connect(master);
    osc.start(start);
    osc.stop(stop + 0.15);
    prev = n.f;
  }
  previewStart = performance.now();
  previewDuration = end + 0.4;
  previewTime = 0;
  if (genSpec) switchTab('gen');
  previewTicker = setInterval(updatePreviewBar, 50);
  previewTimer = setTimeout(stopPreview, previewDuration * 1000);
  $('status').textContent = 'Previsualizando notas…';
}

function updatePreviewBar(){
  if (!previewCtx) return;
  previewTime = Math.min((performance.now() - previewStart) / 1000, previewDuration);
  const fill = $('previewFill');
  if (fill) fill.style.width = (previewTime / Math.max(previewDuration, 0.01) * 100).toFixed(1) + '%';
  const label = $('previewLabel');
  if (label) label.textContent = fmt(previewTime) + ' / ' + fmt(previewDuration) + ' s';
}

function cancelSynth(){
  synthPending = false;
  clearTimeout(synthTimer);
  if (synthController){
    synthController.abort();
    synthController = null;
  }
  $('status').textContent = 'Generación cancelada.';
}

async function synth(){
  if (synthBusy){ synthPending = true; return; }
  if (!notes.length){ $('status').textContent = 'No hay notas.'; return; }
  stopPreview();
  synthBusy = true;
  synthPending = false;
  synthController = new AbortController();
  $('status').textContent = 'Generando WAV…';
  const body = {
    notes,
    glide: +$('glide').value,
    tail: +$('tail').value,
    floor: +$('floor').value,
    vibrato: +$('vibrato').value,
    noise: +$('noise').value
  };
  let d;
  try {
    const res = await fetch('/synth', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body),
      signal: synthController.signal
    });
    d = await res.json();
  } catch (err) {
    synthBusy = false;
    synthController = null;
    if (err.name === 'AbortError') $('status').textContent = 'Generación cancelada.';
    else $('status').textContent = 'Error: ' + err.message;
    return;
  }
  synthBusy = false;
  synthController = null;
  if (d.error){ $('status').textContent = d.error; return; }
  genPath = d.path;
  genSpec = d.spec;
  genAudio.src = enc(d.path) + '&v=' + Date.now();
  $('genName').textContent = d.path.split('/').pop() + ' · ' + fmt(d.duration) + ' s';
  updateSteps(4);
  redraw();
  $('status').textContent = 'WAV generado.';
  if (synthPending){ synthPending = false; synth(); }
}

async function loadList(){
  const res = await fetch('/list');
  const d = await res.json();
  const sel = $('refSelect');
  sel.innerHTML = '';
  const add = (value, text) => {
    const o = document.createElement('option');
    o.value = value; o.textContent = text;
    sel.appendChild(o);
  };
  add(d.video, 'Audio del vídeo');
  if (d.whistle) add(d.whistle, 'Silbido notas (silbido_notas.mp4)');
  if (d.whistle_full) add(d.whistle_full, 'Silbido completo (silbido.mp4)');
  for (const a of d.audios) add(a.path, a.name);
}

async function loadReference(){
  const path = $('refSelect').value;
  if (!path) return;
  $('status').textContent = 'Cargando referencia…';
  const res = await fetch('/reference', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({path})});
  const d = await res.json();
  if (d.error){ $('status').textContent = d.error; return; }
  refPath = d.audio;
  refSpec = d.spec;
  refIsVideo = d.isVideo;
  if (path.toLowerCase().includes('silbido')){
    $('mapMode').value = 'none';
  } else {
    $('mapMode').value = 'quantize';
  }
  refAudio.src = enc(d.audio) + '&v=' + Date.now();
  $('refName').textContent = d.name + ' · ' + fmt(d.duration) + ' s';
  updateSteps(2);
  redraw();
  $('status').textContent = 'Referencia lista.';
  if ($('autoDetect').checked) detect();
}

async function detect(){
  if (!refPath){ $('status').textContent = 'Carga una referencia.'; return; }
  $('status').textContent = 'Detectando notas…';
  const res = await fetch('/detect', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({path: refPath, map: $('mapMode').value})});
  const d = await res.json();
  if (d.error){ $('status').textContent = d.error; return; }
  pushHistory();
  notes = d.notes;
  selected = notes.length ? 0 : -1;
  renderTable();
  updateSteps(3);
  redraw();
  $('status').textContent = notes.length + ' notas detectadas.';
  if ($('autoSynth').checked) synth();
}

async function loadVideo(){
  videoPath = $('videoPath').value;
  $('video').src = enc(videoPath);
  const res = await fetch('/probe?path=' + encodeURIComponent(videoPath));
  const d = await res.json();
  if (!d.error){
    $('duration').value = fmt(d.duration - +$('videoOffset').value + +$('pad').value);
    $('status').textContent = 'Vídeo ' + d.width + '×' + d.height + ' · ' + fmt(d.duration) + ' s';
  }
}

function updateDuration(){
  const d = $('video').duration;
  if (isFinite(d) && d > 0){
    $('duration').value = fmt(d - +$('videoOffset').value + +$('pad').value);
  }
  redraw();
}

async function playSynced(){
  const vo = +$('videoOffset').value, ao = +$('audioOffset').value;
  $('video').currentTime = vo;
  if (genAudio.src){
    lastActive = 'gen';
    genAudio.currentTime = ao;
    genAudio.play().catch(e => { $('status').textContent = 'No se pudo reproducir el WAV: ' + e.message; });
  } else if (refAudio.src){
    lastActive = 'ref';
    refAudio.currentTime = vo;
    refAudio.play().catch(e => { $('status').textContent = 'No se pudo reproducir la referencia: ' + e.message; });
  }
  $('video').play().catch(() => {});
}

function pauseAll(){
  $('video').pause();
  refAudio.pause();
  genAudio.pause();
  stopPreview();
}

function nudge(id, delta){
  const el = $(id);
  el.value = (+el.value + delta).toFixed(2);
  updateDuration();
}

function playRef(){
  if (!refAudio.src){ $('status').textContent = 'Carga primero la referencia.'; return; }
  pauseAll();
  lastActive = 'ref';
  refAudio.currentTime = 0;
  refAudio.play().catch(e => { $('status').textContent = 'No se pudo reproducir la referencia: ' + e.message; });
}

function playGen(){
  if (!genAudio.src){ $('status').textContent = 'Genera primero el WAV.'; return; }
  pauseAll();
  lastActive = 'gen';
  genAudio.currentTime = 0;
  genAudio.play().catch(e => { $('status').textContent = 'No se pudo reproducir el WAV: ' + e.message; });
}

function cursorRefTime(){
  return refIsVideo ? $('video').currentTime : times().refTime;
}

function addNote(){
  const t = Math.max(0, cursorRefTime() - genShift());
  const f = selected >= 0 && notes[selected] ? notes[selected].f : 440;
  notes.push({t, f, d: 0.2, src: f});
  selected = notes.length - 1;
  renderTable(); redraw(); scheduleSynth();
}

function selectedNote(){
  const n = notes[selected];
  if (!n) $('status').textContent = 'Selecciona una nota.';
  return n;
}

function renderEditor(){
  const n = notes[selected];
  $('selLabel').textContent = n ? '#' + (selected + 1) : '—';
  $('selT').textContent = n ? (+n.t).toFixed(2) : '—';
  $('selF').textContent = n ? (+n.f).toFixed(1) : '—';
  $('selD').textContent = n ? (+n.d).toFixed(2) : '—';
  $('allLabel').textContent = notes.length + (notes.length === 1 ? ' nota' : ' notas');
  if (notes.length){
    const fs = notes.map(x => +x.f);
    $('allRange').textContent = Math.round(Math.min(...fs)) + '–' + Math.round(Math.max(...fs)) + ' Hz';
  } else {
    $('allRange').textContent = '—';
  }
}

function pushHistory(){
  globalHistory.push(notes.map(n => ({...n})));
  if (globalHistory.length > 30) globalHistory.shift();
}

function undoGlobal(){
  if (!globalHistory.length) return;
  notes = globalHistory.pop();
  selected = Math.min(selected, notes.length - 1);
  renderTable(); redraw(); scheduleSynth();
}

function transposeAllSt(delta){
  if (!notes.length) return;
  pushHistory();
  const factor = Math.pow(2, delta / 12);
  notes.forEach(n => { n.f = clamp(n.f * factor, 150, 1800); });
  renderTable(); redraw(); scheduleSynth();
}

function transposeAllHz(delta){
  if (!notes.length) return;
  pushHistory();
  notes.forEach(n => { n.f = clamp(n.f + delta, 150, 1800); });
  renderTable(); redraw(); scheduleSynth();
}

function alignAllToSource(){
  if (!notes.length) return;
  pushHistory();
  notes.forEach(n => { n.f = clamp(n.src || n.f, 150, 1800); });
  renderTable(); redraw(); scheduleSynth();
}

function alignSelectedToSource(){
  const n = selectedNote();
  if (!n) return;
  n.f = clamp(n.src || n.f, 150, 1800);
  renderTable(); redraw(); scheduleSynth();
}

function quantizeAllE4D5(){
  if (!notes.length) return;
  pushHistory();
  notes.forEach(n => {
    n.f = E4D5.reduce((a, b) => Math.abs(Math.log(a / n.f)) < Math.abs(Math.log(b / n.f)) ? a : b);
  });
  renderTable(); redraw(); scheduleSynth();
}

function stretchAllE4D5(){
  if (!notes.length) return;
  pushHistory();
  const fs = notes.map(n => +n.f);
  const lo = Math.min(...fs), hi = Math.max(...fs);
  const tlo = E4D5[0], thi = E4D5[E4D5.length - 1];
  notes.forEach(n => {
    if (hi - lo < 1e-6) n.f = tlo;
    else n.f = clamp(tlo * Math.pow(thi / tlo, (Math.log(n.f) - Math.log(lo)) / (Math.log(hi) - Math.log(lo))), tlo, thi);
  });
  renderTable(); redraw(); scheduleSynth();
}

function nudgeSelected(field, delta){
  const n = selectedNote();
  if (!n) return;
  if (field === 't') n.t = Math.max(0, n.t + delta);
  else if (field === 'f') n.f = clamp(n.f + delta, 150, 1800);
  else if (field === 'd') n.d = Math.max(0.05, n.d + delta);
  renderTable(); redraw(); scheduleSynth();
}

function semitone(delta){
  const n = selectedNote();
  if (!n) return;
  n.f = clamp(n.f * Math.pow(2, delta / 12), 150, 1800);
  renderTable(); redraw(); scheduleSynth();
}

function setStartAtCursor(){
  const n = selectedNote();
  if (!n) return;
  n.t = Math.max(0, cursorRefTime() - genShift());
  renderTable(); redraw(); scheduleSynth();
}

function setEndAtCursor(){
  const n = selectedNote();
  if (!n) return;
  const t = Math.max(0, cursorRefTime() - genShift());
  n.d = Math.max(0.05, t - n.t);
  renderTable(); redraw(); scheduleSynth();
}

function seekToNote(){
  const n = selectedNote();
  if (!n) return;
  pauseAll();
  if (genAudio.src){ lastActive = 'gen'; genAudio.currentTime = Math.max(0, n.t); }
  else if (refAudio.src){ lastActive = 'ref'; refAudio.currentTime = Math.max(0, n.t + genShift()); }
  if (refIsVideo){ $('video').currentTime = Math.max(0, +$('videoOffset').value + (n.t - +$('audioOffset').value)); }
  redraw();
}

function duplicateNote(){
  const n = selectedNote();
  if (!n) return;
  notes.push({t: n.t + n.d + 0.05, f: n.f, d: n.d, src: n.src || n.f});
  selected = notes.length - 1;
  renderTable(); redraw(); scheduleSynth();
}

function selectPrev(){
  if (!notes.length) return;
  selected = selected > 0 ? selected - 1 : 0;
  renderTable(); redraw();
}

function selectNext(){
  if (!notes.length) return;
  selected = selected < 0 ? 0 : Math.min(notes.length - 1, selected + 1);
  renderTable(); redraw();
}

window.addEventListener('keydown', e => {
  const tag = (e.target && e.target.tagName) || '';
  if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
  if (e.code === 'Space'){
    e.preventDefault();
    if ($('video').paused) playSynced(); else pauseAll();
  }
  if (e.code === 'ArrowLeft'){ e.preventDefault(); nudge('audioOffset', -0.01); }
  if (e.code === 'ArrowRight'){ e.preventDefault(); nudge('audioOffset', 0.01); }
  if (e.code === 'ArrowUp'){ e.preventDefault(); nudge('videoOffset', 0.01); }
  if (e.code === 'ArrowDown'){ e.preventDefault(); nudge('videoOffset', -0.01); }
});

function deleteSelected(){
  if (selected >= 0){
    notes.splice(selected, 1);
    selected = -1;
    renderTable(); redraw(); scheduleSynth();
  }
}

function clearNotes(){
  notes = [];
  selected = -1;
  renderTable(); redraw(); scheduleSynth();
}

function quantizeTimes(){
  notes.forEach(n => {
    n.t = Math.round(n.t / 0.05) * 0.05;
    n.d = Math.max(0.05, Math.round(n.d / 0.05) * 0.05);
  });
  renderTable(); redraw(); scheduleSynth();
}

async function render(){
  const audio = $('audioChoice').value === 'ref' ? refPath : genPath;
  if (!audio){ $('status').textContent = 'Genera primero el WAV.'; return; }
  $('status').textContent = 'Montando MP4…';
  const body = {
    video: videoPath,
    audio,
    video_offset: +$('videoOffset').value,
    audio_offset: +$('audioOffset').value,
    duration: +$('duration').value,
    pad: +$('pad').value,
    crop: $('crop').value,
    scale: $('scale').value
  };
  const res = await fetch('/render', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  const d = await res.json();
  if (d.error){ $('status').textContent = d.error; return; }
  updateSteps(5);
  $('status').textContent = 'Vídeo generado.';
  $('results').innerHTML = '';
  for (const o of d.outputs){
    const p = document.createElement('p');
    p.innerHTML = '<a href="' + enc(o.path) + '">' + o.name + '</a> · ' + fmt(o.duration) + ' s';
    $('results').appendChild(p);
  }
}

function saveProject(){
  const data = {
    notes,
    reference: $('refSelect').value,
    video: $('videoPath').value,
    videoOffset: +$('videoOffset').value,
    audioOffset: +$('audioOffset').value,
    pad: +$('pad').value,
    duration: +$('duration').value,
    crop: $('crop').value,
    scale: $('scale').value,
    glide: +$('glide').value,
    tail: +$('tail').value,
    floor: +$('floor').value,
    vibrato: +$('vibrato').value,
    noise: +$('noise').value
  };
  const blob = new Blob([JSON.stringify(data, null, 2)], {type: 'application/json'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'proyecto_theremin.json';
  a.click();
}

function loadProject(file){
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    try {
      const d = JSON.parse(reader.result);
      notes = d.notes || [];
      if (d.reference) $('refSelect').value = d.reference;
      if (d.video) $('videoPath').value = d.video;
      $('videoOffset').value = d.videoOffset ?? 0;
      $('audioOffset').value = d.audioOffset ?? 0;
      $('pad').value = d.pad ?? 3;
      $('duration').value = d.duration ?? 20;
      $('crop').value = d.crop ?? '416:288:22:26';
      $('scale').value = d.scale ?? '1280:720';
      $('glide').value = d.glide ?? 0.1;
      $('tail').value = d.tail ?? 2;
      $('floor').value = d.floor ?? 0.55;
      $('vibrato').value = d.vibrato ?? 0.0035;
      $('noise').value = d.noise ?? 0;
      selected = -1;
      renderTable(); redraw(); synth();
    } catch (err){
      $('status').textContent = 'Proyecto inválido.';
    }
  };
  reader.readAsText(file);
}

async function init(){
  for (const [name, el] of [['referencia', refAudio], ['generado', genAudio], ['vídeo', video]]){
    el.addEventListener('error', () => {
      const e = el.error;
      $('status').textContent = name + ': error de medio ' + (e ? e.code + ' · ' + e.message : '');
    });
  }
  const h = location.hash.replace('#', '');
  if (h === 'gen' || h === 'overlay') tab = h;
  bindCanvas('specCanvas');
  bindTabs();
  bindHoldButtons();
  document.querySelectorAll('.tab').forEach(b => b.classList.toggle('on', b.dataset.tab === tab));
  updateSteps(1);
  await loadList();
  const wanted = new URLSearchParams(location.search).get('ref');
  if (wanted){
    const opt = [...$('refSelect').options].find(o => o.value.toLowerCase().includes(wanted.toLowerCase()));
    if (opt) $('refSelect').value = opt.value;
  }
  loadVideo();
  loadReference();
  renderTable();
  requestAnimationFrame(paint);
}
init();
</script>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, content_type, data, extra=None):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, code, payload):
        self._send(code, "application/json",
                   json.dumps(payload).encode("utf-8"))

    def _body(self):
        length = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(length) or b"{}")

    def do_GET(self):
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        if parsed.path == "/":
            page = (PAGE.replace("__VIDEO__", str(DEFAULT_VIDEO)))
            self._send(200, "text/html; charset=utf-8", page.encode("utf-8"))
            return
        if parsed.path == "/list":
            self._json(200, {
                "audios": audio_files(DEFAULT_AUDIO_DIR),
                "videos": video_files(MEDIA_DIR),
                "video": str(DEFAULT_VIDEO),
                "whistle": str(DEFAULT_WHISTLE) if DEFAULT_WHISTLE.exists() else "",
                "whistle_full": str(DEFAULT_WHISTLE_FULL) if DEFAULT_WHISTLE_FULL.exists() else "",
            })
            return
        if parsed.path == "/probe":
            path = Path(query.get("path", [""])[0]).expanduser()
            if not path.is_file():
                self._json(404, {"error": "no existe"})
                return
            try:
                self._json(200, probe(path))
            except Exception as exc:
                self._json(500, {"error": str(exc)})
            return
        if parsed.path == "/media":
            path = Path(query.get("path", [""])[0]).expanduser()
            if not path.is_file():
                self._send(404, "text/plain", b"not found")
                return
            ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            size = path.stat().st_size
            range_header = self.headers.get("Range")
            if range_header and range_header.startswith("bytes="):
                start_s, _, end_s = range_header[6:].partition("-")
                start = int(start_s or 0)
                end = int(end_s) if end_s else size - 1
                end = min(end, size - 1)
                length = max(0, end - start + 1)
                with open(path, "rb") as handle:
                    handle.seek(start)
                    data = handle.read(length)
                self.send_response(206)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(length))
                self.send_header("Content-Range",
                                  f"bytes {start}-{end}/{size}")
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                try:
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            with open(path, "rb") as handle:
                data = handle.read()
            self._send(200, ctype, data, {"Accept-Ranges": "bytes"})
            return
        if parsed.path == "/favicon.ico":
            self._send(204, "image/x-icon", b"")
            return
        self._send(404, "text/plain", b"not found")

    def do_POST(self):
        try:
            body = self._body()
            if self.path == "/reference":
                path = Path(body["path"]).expanduser()
                audio = reference_audio(path)
                self._json(200, {
                    "audio": str(audio),
                    "spec": compute_spectrogram(audio),
                    "isVideo": path.suffix.lower() in VIDEO_EXT,
                    "duration": probe(audio)["duration"],
                    "name": path.name,
                })
                return
            if self.path == "/detect":
                path = Path(body["path"]).expanduser()
                notes = track_and_segment(audio_to_mono(path))
                mode = body.get("map", "quantize")
                if mode is True:
                    mode = "stretch"
                elif mode is False:
                    mode = "none"
                notes = map_to_e4d5(notes, str(mode))
                self._json(200, {"notes": notes})
                return
            if self.path == "/synth":
                notes = body.get("notes", [])
                rendered = render_from_notes(
                    notes,
                    glide=float(body.get("glide", 0.10)),
                    tail=float(body.get("tail", 2.0)),
                    floor=float(body.get("floor", 0.55)),
                    vibrato=float(body.get("vibrato", 0.0035)),
                    noise=float(body.get("noise", 0.0)),
                )
                SYNTH_DIR.mkdir(parents=True, exist_ok=True)
                out = SYNTH_DIR / f"theremin_{time.strftime('%Y%m%d_%H%M%S')}.wav"
                write_wav(out, rendered)
                cleanup_synth()
                self._json(200, {
                    "path": str(out),
                    "duration": len(rendered) / SR,
                    "spec": compute_spectrogram(out),
                })
                return
            if self.path == "/render":
                outputs = [render_one(
                    Path(body["video"]).expanduser(),
                    Path(body["audio"]).expanduser(),
                    float(body.get("video_offset", 0.0)),
                    float(body.get("audio_offset", 0.0)),
                    float(body.get("duration", 20.0)),
                    float(body.get("pad", 3.0)),
                    str(body.get("crop", "416:288:22:26")),
                    str(body.get("scale", "1280:720")),
                    OUT_DIR,
                )]
                self._json(200, {"outputs": outputs})
                return
            self._json(404, {"error": "not found"})
        except Exception as exc:
            self._json(500, {"error": str(exc)})


def main():
    SYNTH_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer(("127.0.0.1", 8765), Handler)
    url = "http://127.0.0.1:8765"
    print(f"Abre {url}")
    threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    server.serve_forever()


if __name__ == "__main__":
    main()
