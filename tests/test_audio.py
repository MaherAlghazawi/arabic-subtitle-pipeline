import wave

import pytest
from conftest import needs_ffmpeg

from subpipe import audio
from subpipe.audio import AudioError, extract_audio


@needs_ffmpeg
def test_extracts_mono_16k(tone_video, tmp_path):
    wav = extract_audio(tone_video, tmp_path / "a.wav")
    with wave.open(str(wav)) as w:
        assert w.getnchannels() == 1
        assert w.getframerate() == 16000
        assert w.getsampwidth() == 2


@needs_ffmpeg
def test_no_audio_stream_is_clear_error(silent_video, tmp_path):
    with pytest.raises(AudioError, match="no audio stream"):
        extract_audio(silent_video, tmp_path / "a.wav")


def test_missing_ffmpeg_is_clear_error(tmp_path, monkeypatch):
    f = tmp_path / "x.mp4"
    f.write_bytes(b"0")
    monkeypatch.setattr(audio.shutil, "which", lambda _: None)
    with pytest.raises(AudioError, match="not found on PATH"):
        extract_audio(f, tmp_path / "a.wav")


def test_missing_input_file(tmp_path):
    with pytest.raises(AudioError, match="not found"):
        extract_audio(tmp_path / "nope.mp4", tmp_path / "a.wav")
