"""
Audio Module
see https://github.com/belangeo/pyo
see https://belangeo.github.io/pyo/about.html
By: agarnung
"""

import math
import random
import shutil
import struct
import subprocess
import threading

from pyo import *


TIMBRES = {
    "sine": {"harmonics": (), "vibrato_depth": 0.0, "noise": 0.0},
    "theremin": {"harmonics": (0.05, 0.015), "vibrato_depth": 0.0035, "noise": 0.0},
    "breathy": {"harmonics": (0.04, 0.01), "vibrato_depth": 0.003, "noise": 0.02},
    "organ": {"harmonics": (0.12, 0.06, 0.03), "vibrato_depth": 0.0, "noise": 0.0},
}


class AudioMeter:
    """Receives the RMS level of each output channel."""

    def __init__(self):
        self.rms = [0.0, 0.0]

    def setRms(self, left, right):
        self.rms = [float(left), float(right)]


class Audio:
    """
    Class representing an audio proxy for audio signals managment.

    backend="pyo"   -> PortAudio (needs an output device that pyo can see).
    backend="aplay" -> ALSA/PipeWire through `aplay -D default`, which reaches
                       the internal speakers even when pyo cannot see them.
    backend="null"  -> no output; useful for tests and for offline rendering.

    timbre: "sine" | "theremin" | "breathy" | "organ". The preset defines
    the harmonic gains, vibrato depth and breath noise; explicit values override
    them. glide is the portamento time in seconds, attack/release shape the
    amplitude envelope and floor keeps a minimum amplitude.
    """

    def __init__(
        self,
        initial_frequency=440,
        initial_volume=0.5,
        output_device=None,
        sample_rate=48000,
        channels=2,
        buffer_size=256,
        duplex=0,
        backend="pyo",
        timbre="theremin",
        harmonics=None,
        vibrato_hz=5.2,
        vibrato_depth=None,
        noise=None,
        glide=0.08,
        attack=0.02,
        release=0.15,
        floor=0.0,
        echo=True,
        echo_delays_ms=(17, 29, 41),
        echo_gains=(0.18, 0.13, 0.09),
    ) -> None:
        self.frequency = float(initial_frequency)
        self.volume = max(0.0, min(1.0, float(initial_volume)))
        self.channels = int(channels)
        self.sample_rate = int(sample_rate)
        self.backend = str(backend).lower()
        self.meter = AudioMeter()

        preset = TIMBRES.get(str(timbre).lower(), TIMBRES["theremin"])
        self.timbre = str(timbre).lower()
        self.harmonics = tuple(
            float(gain) for gain in (harmonics if harmonics else preset["harmonics"])
        )
        self.vibrato_hz = float(vibrato_hz)
        self.vibrato_depth = float(
            vibrato_depth if vibrato_depth is not None else preset["vibrato_depth"]
        )
        self.noise = float(noise if noise is not None else preset["noise"])
        self.glide = max(0.0, float(glide))
        self.attack = max(1e-4, float(attack))
        self.release = max(1e-4, float(release))
        self.floor = max(0.0, min(1.0, float(floor)))
        self.echo = bool(echo)
        self.echo_delays_ms = tuple(float(d) for d in (echo_delays_ms or ()))
        self.echo_gains = tuple(float(g) for g in (echo_gains or ()))

        self.server = None
        self.oscillator = None
        self.frequency_signal = None
        self.volume_signal = None
        self.output = None
        self.output_device = output_device

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread = None
        self._proc = None

        if self.backend == "aplay":
            self._init_state(buffer_size, initial_frequency, initial_volume)
            self._init_aplay(output_device)
        elif self.backend == "null":
            self._init_state(buffer_size, initial_frequency, initial_volume)
        else:
            self._init_pyo(
                initial_frequency=initial_frequency,
                initial_volume=initial_volume,
                output_device=output_device,
                sample_rate=sample_rate,
                channels=channels,
                buffer_size=buffer_size,
                duplex=duplex,
            )

    def _init_state(self, buffer_size, initial_frequency, initial_volume):
        self._chunk = max(64, int(buffer_size))
        self._dt = 1.0 / self.sample_rate
        self._two_pi = 2.0 * math.pi
        self._phase = 0.0
        self._time = 0.0
        self._amp = max(0.0, min(1.0, float(initial_volume)))
        self._log_freq = math.log(max(1.0, float(initial_frequency)))
        self._noise_hp = 0.0
        self._noise_lp = 0.0
        self._noise_prev = 0.0
        self._rng = random.Random(7)
        self._echo = []
        self._echo_pos = 0
        self._echo_size = 1
        if self.echo and self.echo_delays_ms and self.echo_gains:
            max_delay = max(self.echo_delays_ms)
            self._echo_size = int(max_delay / 1000.0 * self.sample_rate) + 1
            self._echo = [0.0] * self._echo_size

    def _init_pyo(
        self,
        initial_frequency,
        initial_volume,
        output_device,
        sample_rate,
        channels,
        buffer_size,
        duplex,
    ):
        self.server = Server(
            sr=int(sample_rate),
            nchnls=self.channels,
            buffersize=int(buffer_size),
            duplex=int(duplex),
        )
        device = self._resolve_output_device(output_device)
        if device is not None:
            self.server.setOutputDevice(device)
        self.output_device = device
        self.server.boot()
        if not self.server.getIsBooted():
            raise RuntimeError(
                "Pyo could not boot the audio server. Set audio.output_device "
                "in config.yaml to a valid output from `python3 -c "
                "'import pyo; pyo.pa_list_devices()'`."
            )

        self.server.setMeter(self.meter)
        self.frequency_signal = Sig(float(initial_frequency))
        glide_time = max(0.001, self.glide) if self.glide > 0 else 0.001
        frequency_port = Port(
            self.frequency_signal,
            risetime=glide_time,
            falltime=glide_time,
        )
        vibrato = Sine(freq=self.vibrato_hz, mul=self.vibrato_depth)
        frequency = frequency_port * (1.0 + vibrato)
        self.oscillator = Sine(freq=frequency, mul=1.0)
        for order, gain in enumerate(self.harmonics, start=2):
            self.oscillator = self.oscillator + Sine(freq=frequency * order, mul=gain)
        if self.noise > 0:
            breath = Noise(mul=self.noise)
            breath = Biquad(breath, freq=800.0, q=0.7, type=2)
            self.oscillator = self.oscillator + breath
        self.volume_signal = Sig(float(initial_volume))
        volume_port = Port(
            self.volume_signal,
            risetime=max(0.001, self.attack),
            falltime=max(0.001, self.release),
        )
        base_output = self.oscillator * volume_port
        self.output = base_output
        if self.echo and self.echo_delays_ms and self.echo_gains:
            for delay_ms, gain in zip(self.echo_delays_ms, self.echo_gains):
                self.output = self.output + Delay(
                    base_output, delay=float(delay_ms) / 1000.0, mul=float(gain)
                )

    def _init_aplay(self, output_device):
        if shutil.which("aplay") is None:
            raise RuntimeError(
                "aplay not found. Install alsa-utils or set audio.backend: pyo."
            )
        if isinstance(output_device, int):
            print(
                "aplay backend uses ALSA PCM names, not pyo indices; "
                f"using 'default' instead of {output_device}."
            )
            output_device = "default"
        self.output_device = str(output_device) if output_device else "default"

    def _next_sample(self):
        target_freq = max(1.0, self.frequency)
        if self.glide > 0:
            alpha = 1.0 - math.exp(-self._dt / self.glide)
            self._log_freq += alpha * (math.log(target_freq) - self._log_freq)
            freq = math.exp(self._log_freq)
        else:
            freq = target_freq
            self._log_freq = math.log(target_freq)

        target_volume = max(0.0, min(1.0, self.volume))
        if target_volume > self._amp:
            coeff = 1.0 - math.exp(-self._dt / self.attack)
        else:
            coeff = 1.0 - math.exp(-self._dt / self.release)
        self._amp += coeff * (target_volume - self._amp)
        amplitude = self.floor + (1.0 - self.floor) * self._amp

        vibrato = 1.0
        if self.vibrato_depth > 0:
            vibrato += self.vibrato_depth * math.sin(
                self._two_pi * self.vibrato_hz * self._time
            )
        self._time += self._dt
        self._phase += self._two_pi * freq * vibrato * self._dt
        if self._phase > self._two_pi:
            self._phase -= self._two_pi * math.floor(self._phase / self._two_pi)

        sample = math.sin(self._phase)
        for order, gain in enumerate(self.harmonics, start=2):
            sample += gain * math.sin(order * self._phase)

        if self.noise > 0:
            white = self._rng.uniform(-1.0, 1.0)
            hp_coeff = 1.0 / (1.0 + self._two_pi * 200.0 * self._dt)
            high = hp_coeff * (self._noise_hp + white - self._noise_prev)
            self._noise_hp = high
            self._noise_prev = white
            lp_coeff = (
                self._two_pi * 1500.0 * self._dt
                / (1.0 + self._two_pi * 1500.0 * self._dt)
            )
            self._noise_lp += lp_coeff * (high - self._noise_lp)
            sample += self.noise * self._noise_lp

        sample *= amplitude

        if self._echo and self.echo_delays_ms and self.echo_gains:
            self._echo[self._echo_pos] = sample
            for delay_ms, gain in zip(self.echo_delays_ms, self.echo_gains):
                delay_samples = int(delay_ms / 1000.0 * self.sample_rate)
                if delay_samples <= 0:
                    continue
                index = (self._echo_pos - delay_samples) % self._echo_size
                sample += gain * self._echo[index]
            self._echo_pos = (self._echo_pos + 1) % self._echo_size

        return max(-1.0, min(1.0, sample))

    def _resolve_output_device(self, device):
        if isinstance(device, str):
            names, indices = pa_get_output_devices()
            for index, name in zip(indices, names):
                if device.lower() in name.lower():
                    return int(index)
            raise ValueError(f"No audio output device matches {device!r}")

        if device is not None:
            index = int(device)
            if pa_get_output_max_channels(index) >= self.channels:
                return index
            print(
                f"Audio output device {index} has fewer than {self.channels} "
                "channels; selecting another output automatically."
            )

        return self._auto_output_device()

    def _auto_output_device(self):
        try:
            default = pa_get_default_output()
            if pa_get_output_max_channels(default) >= self.channels:
                return default
        except Exception:
            pass

        try:
            names, indices = pa_get_output_devices()
            for wanted in ("SPEAKER", "HEADPHONE", "JACK"):
                for index, name in zip(indices, names):
                    if (
                        wanted in name.upper()
                        and "HDMI" not in name.upper()
                        and pa_get_output_max_channels(index) >= self.channels
                    ):
                        return int(index)
            for index, name in zip(indices, names):
                if (
                    "HDMI" not in name.upper()
                    and pa_get_output_max_channels(index) >= self.channels
                ):
                    return int(index)
            for index in indices:
                if pa_get_output_max_channels(index) >= self.channels:
                    return int(index)
        except Exception:
            pass

        return None

    def _aplay_loop(self):
        while not self._stop_event.is_set():
            frames = bytearray()
            for _ in range(self._chunk):
                sample = int(32767 * self._next_sample())
                if self.channels == 1:
                    frames += struct.pack("<h", sample)
                else:
                    frames += struct.pack(
                        "<" + "h" * self.channels, *([sample] * self.channels)
                    )
            try:
                self._proc.stdin.write(frames)
            except (BrokenPipeError, ValueError, AttributeError):
                break
            rms = self._amp / math.sqrt(2.0)
            self.meter.setRms(rms, rms)

    def start(self):
        if self.backend == "aplay":
            if self._thread is not None:
                return
            cmd = [
                "aplay",
                "-q",
                "-D",
                self.output_device,
                "-f",
                "S16_LE",
                "-r",
                str(self.sample_rate),
                "-c",
                str(self.channels),
                "-t",
                "raw",
                "-B",
                "50000",
                "-F",
                "10000",
            ]
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
            )
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._aplay_loop, daemon=True)
            self._thread.start()
            return

        if self.backend == "null":
            return

        self.output.out()
        self.server.start()

    def stop(self):
        """Stop the audio output gracefully."""
        if self.backend == "aplay":
            self._stop_event.set()
            if self._proc is not None:
                try:
                    self._proc.stdin.close()
                except Exception:
                    pass
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=1)
                except Exception:
                    pass
            if self._thread is not None:
                self._thread.join(timeout=1)
            self._thread = None
            self._proc = None
            return

        if self.backend == "null":
            return

        try:
            self.server.stop()
            self.server.shutdown()
        except Exception as e:
            print(f"Error while stopping the server: {e}")

    def showGUI(self):
        """Show the server's graphical interface (pyo backend only)."""
        if self.backend == "pyo":
            self.server.gui(locals())

    def update_frequency(self, value):
        """Updates the oscillator's target frequency."""
        with self._lock:
            self.frequency = float(value)
        if self.frequency_signal is not None:
            self.frequency_signal.value = self.frequency

    def update_volume(self, value):
        """Updates the oscillator's target volume (0-100)."""
        with self._lock:
            self.volume = max(0.0, min(1.0, float(value) / 100.0))
        if self.volume_signal is not None:
            self.volume_signal.value = self.volume


def main():
    audio = Audio(initial_frequency=440, initial_volume=0.5, backend="aplay")
    audio.start()
    audio.showGUI()
    audio.stop()


if __name__ == "__main__":
    main()
