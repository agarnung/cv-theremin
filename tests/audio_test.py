import math
from unittest.mock import MagicMock, patch

import pytest

from modules.AudioModule import Audio, TIMBRES


def make_audio(**kwargs):
    options = dict(
        backend="null",
        initial_frequency=440,
        initial_volume=0.0,
        glide=0.0,
        attack=0.001,
        release=0.001,
        timbre="sine",
        harmonics=[],
        vibrato_depth=0.0,
        noise=0.0,
        echo=False,
    )
    options.update(kwargs)
    return Audio(**options)


def test_frequency_updates():
    audio = make_audio()
    audio.update_frequency(880)
    for _ in range(100):
        audio._next_sample()
    assert audio.frequency == 880
    assert math.exp(audio._log_freq) == pytest.approx(880, rel=1e-6)


def test_volume_envelope_attack_and_release():
    audio = make_audio(attack=0.01, release=0.01)
    audio.update_volume(100)
    for _ in range(int(0.05 * audio.sample_rate)):
        audio._next_sample()
    assert audio._amp == pytest.approx(1.0, abs=0.02)

    audio.update_volume(0)
    for _ in range(int(0.05 * audio.sample_rate)):
        audio._next_sample()
    assert audio._amp == pytest.approx(0.0, abs=0.02)


def test_timbre_presets():
    for name, preset in TIMBRES.items():
        audio = make_audio(timbre=name, harmonics=[], vibrato_depth=None, noise=None)
        assert audio.harmonics == preset["harmonics"]
        assert audio.vibrato_depth == preset["vibrato_depth"]
        assert audio.noise == preset["noise"]


def test_explicit_harmonics_override_preset():
    audio = make_audio(timbre="sine", harmonics=[0.2, 0.1])
    assert audio.harmonics == (0.2, 0.1)


def test_glide_is_gradual():
    audio = make_audio(glide=0.1)
    audio.update_frequency(880)
    for _ in range(int(0.05 * audio.sample_rate)):
        audio._next_sample()
    middle = math.exp(audio._log_freq)
    assert 440 < middle < 880

    for _ in range(int(1.0 * audio.sample_rate)):
        audio._next_sample()
    assert math.exp(audio._log_freq) == pytest.approx(880, rel=1e-3)


def test_floor_keeps_minimum_amplitude():
    audio = make_audio(floor=0.5)
    audio.update_volume(0)
    for _ in range(1000):
        audio._next_sample()
    sample = audio._next_sample()
    assert abs(sample) <= 0.6
    assert audio._amp == pytest.approx(0.0, abs=0.01)


def test_aplay_command_uses_default_device():
    proc = MagicMock()
    with patch("modules.AudioModule.shutil.which", return_value="/usr/bin/aplay"), \
            patch("modules.AudioModule.subprocess.Popen", return_value=proc) as popen:
        audio = Audio(backend="aplay", output_device=None)
        audio.start()
        command = popen.call_args.args[0]
        assert command[0] == "aplay"
        assert command[command.index("-D") + 1] == "default"
        audio.stop()
