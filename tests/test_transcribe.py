"""Transcription: time helpers, chunking, outputs and the whole pipeline with a fake model.

Nothing here needs ffmpeg, faster-whisper or a model download: the media tooling and the model are replaced.
"""
from __future__ import annotations

import json
import sys
import types
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import frame_extractor
from frame_extractor import transcribe
from frame_extractor.transcribe import (
    MEMORY_RETRIES,
    MEMORY_RETRY_WAIT,
    SAMPLE_RATE,
    TranscriptionError,
    TranscriptionResult,
    TranscriptionSetupError,
    TranscriptSegment,
    format_timestamp,
    load_transcript,
    merge_segments,
    parse_time,
    plan_chunks,
    transcribe_media,
    write_srt,
    write_txt,
)


def write_wav(path: Path, seconds: float, *, rate: int = SAMPLE_RATE, samples: np.ndarray | None = None) -> Path:
    data = samples if samples is not None else np.zeros(int(seconds * rate), dtype="<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(data.tobytes())
    return path


def noise(seconds: float) -> np.ndarray:
    return np.random.default_rng(0).integers(-8000, 8000, int(seconds * SAMPLE_RATE), dtype=np.int16)


@pytest.fixture
def sleeps(monkeypatch):
    """Record the retry waits instead of sleeping."""
    waited: list[float] = []
    monkeypatch.setattr(transcribe.time, "sleep", waited.append)
    return waited


# ---- time helpers -----------------------------------------------------------------

def test_parse_time_none_means_not_set():
    assert parse_time(None) is None


@pytest.mark.parametrize("value, expected", [
    (90, 90.0), (90.5, 90.5), ("90", 90.0), ("90,5", 90.5), ("01:30", 90.0),
    ("1:02:03", 3723.0), ("1:02:03.5", 3723.5), (" 7 ", 7.0),
])
def test_parse_time_accepts(value, expected):
    assert parse_time(value) == pytest.approx(expected)


@pytest.mark.parametrize("value", ["abc", "", "1:75", "1:75:00", "1:2:3:4", "-5", "nan", "inf", -1])
def test_parse_time_rejects(value):
    with pytest.raises(TranscriptionError, match="Invalid time"):
        parse_time(value)


@pytest.mark.parametrize("seconds, kwargs, expected", [
    (0, {}, "00:00:00"),
    (3723.456, {}, "01:02:03"),
    (3723.456, {"millis": True}, "01:02:03.456"),
    (3723.456, {"millis": True, "separator": ","}, "01:02:03,456"),
    (-3, {}, "00:00:00"),
])
def test_format_timestamp(seconds, kwargs, expected):
    assert format_timestamp(seconds, **kwargs) == expected


# ---- ffmpeg -----------------------------------------------------------------------

def test_find_ffmpeg_prefers_the_executable_on_path(monkeypatch):
    monkeypatch.setattr(transcribe.shutil, "which", lambda name: "/opt/bin/ffmpeg")
    assert transcribe.find_ffmpeg() == "/opt/bin/ffmpeg"


def test_find_ffmpeg_falls_back_to_imageio_ffmpeg(monkeypatch):
    bundled = types.ModuleType("imageio_ffmpeg")
    bundled.get_ffmpeg_exe = lambda: "/bundled/ffmpeg"
    monkeypatch.setattr(transcribe.shutil, "which", lambda name: None)
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", bundled)
    assert transcribe.find_ffmpeg() == "/bundled/ffmpeg"


def test_find_ffmpeg_explains_how_to_get_it(monkeypatch):
    monkeypatch.setattr(transcribe.shutil, "which", lambda name: None)
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", None)  # makes the import fail
    with pytest.raises(TranscriptionSetupError, match="ffmpeg not found") as excinfo:
        transcribe.find_ffmpeg()
    assert "imageio-ffmpeg" in str(excinfo.value)


def test_probe_duration_uses_ffprobe_when_available(monkeypatch):
    monkeypatch.setattr(transcribe.shutil, "which", lambda name: "ffprobe")
    monkeypatch.setattr(transcribe, "_run", lambda cmd: SimpleNamespace(stdout="12.5\n", stderr="", returncode=0))
    assert transcribe.probe_duration(Path("talk.mp4")) == 12.5


def test_probe_duration_falls_back_to_the_ffmpeg_banner(monkeypatch):
    banner = "Input #0, mov\n  Duration: 01:02:03.50, start: 0.000000, bitrate: 128 kb/s\n"
    monkeypatch.setattr(transcribe.shutil, "which", lambda name: None)
    monkeypatch.setattr(transcribe, "_run", lambda cmd: SimpleNamespace(stdout="", stderr=banner, returncode=1))
    assert transcribe.probe_duration(Path("talk.mp4"), "ffmpeg") == pytest.approx(3723.5)


def test_probe_duration_is_none_when_unknown(monkeypatch):
    monkeypatch.setattr(transcribe.shutil, "which", lambda name: None)
    assert transcribe.probe_duration(Path("talk.mp4")) is None


def test_extract_audio_builds_the_ffmpeg_command(monkeypatch, tmp_path):
    commands: list[list[str]] = []

    def fake_run(cmd):
        commands.append(cmd)
        write_wav(Path(cmd[-1]), 1)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(transcribe, "_run", fake_run)
    wav = tmp_path / "out.wav"
    assert transcribe.extract_audio(Path("áudio.mp4"), wav, 10.0, 30.0, "ffmpeg") == wav
    (cmd,) = commands
    assert cmd[0] == "ffmpeg" and str(wav) == cmd[-1]
    assert cmd[cmd.index("-ss") + 1] == "10.000"
    assert cmd[cmd.index("-t") + 1] == "20.000"  # duration of the window, not its end
    assert cmd[cmd.index("-ar") + 1] == str(SAMPLE_RATE) and cmd[cmd.index("-ac") + 1] == "1"
    assert cmd[cmd.index("-i") + 1] == "áudio.mp4"


@pytest.mark.parametrize("stderr, message", [
    ("Stream map '0:a:0' matches no streams.", "No audio stream"),
    ("Invalid data found when processing input", "ffmpeg failed to extract audio"),
])
def test_extract_audio_reports_ffmpeg_failures(monkeypatch, tmp_path, stderr, message):
    monkeypatch.setattr(transcribe, "_run", lambda cmd: SimpleNamespace(returncode=1, stdout="", stderr=stderr))
    with pytest.raises(TranscriptionError, match=message):
        transcribe.extract_audio(Path("talk.mp4"), tmp_path / "out.wav", ffmpeg="ffmpeg")


def test_read_wav_returns_int16_samples(tmp_path):
    samples = np.arange(-100, 100, dtype="<i2")
    assert np.array_equal(transcribe.read_wav(write_wav(tmp_path / "a.wav", 0, samples=samples)), samples)


def test_read_wav_rejects_unexpected_formats(tmp_path):
    with pytest.raises(TranscriptionError, match="Unexpected WAV format"):
        transcribe.read_wav(write_wav(tmp_path / "a.wav", 1, rate=44_100))


def test_read_wav_rejects_files_that_are_not_wav(tmp_path):
    broken = tmp_path / "a.wav"
    broken.write_bytes(b"nope")
    with pytest.raises(TranscriptionError, match="Cannot read extracted audio"):
        transcribe.read_wav(broken)


# ---- chunking ---------------------------------------------------------------------

def test_short_audio_is_a_single_chunk():
    samples = np.zeros(10 * SAMPLE_RATE, dtype=np.int16)
    assert plan_chunks(samples, 300) == [(0, len(samples))]
    assert plan_chunks(samples, 0) == [(0, len(samples))]  # chunking disabled


def test_chunks_are_cut_inside_the_pause_nearest_to_the_boundary():
    samples = noise(100)
    samples[int(29.0 * SAMPLE_RATE):int(30.5 * SAMPLE_RATE)] = 0  # a 1.5 s pause around the 30 s boundary
    chunks = plan_chunks(samples, 30)
    assert len(chunks) >= 3
    assert 29.0 * SAMPLE_RATE <= chunks[0][1] <= 30.5 * SAMPLE_RATE
    assert chunks[0][0] == 0 and chunks[-1][1] == len(samples)
    assert all(left[1] == right[0] for left, right in zip(chunks, chunks[1:], strict=False))  # no gaps, no overlap
    assert all(end - begin <= 37.5 * SAMPLE_RATE for begin, end in chunks)


# ---- segments and outputs ------------------------------------------------------------

@pytest.mark.parametrize("kwargs, expected", [
    ({}, False),
    ({"avg_logprob": -1.5}, True),
    ({"compression_ratio": 3.0}, True),
    ({"no_speech_prob": 0.7, "avg_logprob": -0.8}, True),
    ({"no_speech_prob": 0.7, "avg_logprob": -0.5}, False),  # silence alone does not make a segment suspect
])
def test_low_confidence_follows_whisper_thresholds(kwargs, expected):
    assert TranscriptSegment(0, 1, "text", **kwargs).low_confidence is expected


def test_merge_segments_replaces_by_midpoint():
    base = [TranscriptSegment(0, 2, "a"), TranscriptSegment(2, 4, "b"), TranscriptSegment(4, 6, "c")]
    merged = merge_segments(base, [TranscriptSegment(2.1, 3.9, "B")], start=2, end=4)
    assert [s.text for s in merged] == ["a", "B", "c"]


def test_txt_and_srt_outputs(tmp_path):
    segments = [TranscriptSegment(1.0, 2.5, "olá"), TranscriptSegment(65.25, 66.0, "mundo")]
    txt = write_txt(segments, tmp_path / "talk.txt")
    srt = write_srt(segments, tmp_path / "talk.srt")
    assert txt.read_bytes() == "[00:00:01] olá\n[00:01:05] mundo\n".encode()  # UTF-8, LF even on Windows
    assert srt.read_bytes() == (
        "1\n00:00:01,000 --> 00:00:02,500\nolá\n\n2\n00:01:05,250 --> 00:01:06,000\nmundo\n".encode()
    )


def test_empty_transcript_writes_empty_files(tmp_path):
    assert write_txt([], tmp_path / "a.txt").read_text(encoding="utf-8") == ""
    assert write_srt([], tmp_path / "a.srt").read_text(encoding="utf-8") == ""


def test_load_transcript_rejects_unreadable_files(tmp_path):
    broken = tmp_path / "talk.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(TranscriptionError, match="Cannot read transcript JSON"):
        load_transcript(broken)
    with pytest.raises(TranscriptionError, match="Cannot read transcript JSON"):
        load_transcript(tmp_path / "missing.json")


# ---- model loading --------------------------------------------------------------------

def install_fake_faster_whisper(monkeypatch, factory):
    module = types.ModuleType("faster_whisper")
    module.WhisperModel = factory
    monkeypatch.setitem(sys.modules, "faster_whisper", module)


def test_load_model_passes_the_settings_to_faster_whisper(monkeypatch):
    created = []

    def factory(model, **kwargs):
        created.append((model, kwargs))
        return "the-model"

    install_fake_faster_whisper(monkeypatch, factory)
    assert transcribe.load_model("tiny", "cpu", "int8", 2, True) == "the-model"
    assert created == [("tiny", {"device": "cpu", "compute_type": "int8", "cpu_threads": 2, "local_files_only": True})]


def test_load_model_requires_the_transcribe_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    with pytest.raises(TranscriptionSetupError, match="faster-whisper is not installed"):
        transcribe.load_model("tiny")


def test_load_model_rejects_invalid_model_settings(monkeypatch):
    def factory(model, **kwargs):
        raise ValueError("Invalid model size 'bogus'")

    install_fake_faster_whisper(monkeypatch, factory)
    with pytest.raises(TranscriptionError, match="Cannot load model 'bogus'"):
        transcribe.load_model("bogus")


def test_load_model_points_to_the_download_source_when_it_fails(monkeypatch):
    def factory(model, **kwargs):
        raise OSError("no network")

    install_fake_faster_whisper(monkeypatch, factory)
    with pytest.raises(TranscriptionError) as excinfo:
        transcribe.load_model("tiny")
    assert "https://huggingface.co/Systran/faster-whisper-tiny" in str(excinfo.value)
    assert "OSError: no network" in str(excinfo.value)


def test_load_model_retries_allocation_failures(monkeypatch, sleeps):
    attempts = []

    def factory(model, **kwargs):
        attempts.append(model)
        if len(attempts) < 3:
            raise RuntimeError("mkl_malloc: failed to allocate memory")
        return "the-model"

    install_fake_faster_whisper(monkeypatch, factory)
    messages: list[str] = []
    assert transcribe.load_model("small", status_callback=messages.append) == "the-model"
    assert sleeps == [MEMORY_RETRY_WAIT] * 2
    assert len(messages) == 2 and "Not enough memory" in messages[0]


def test_load_model_gives_up_when_memory_never_frees_up(monkeypatch, sleeps):
    def factory(model, **kwargs):
        raise MemoryError("bad_alloc")

    install_fake_faster_whisper(monkeypatch, factory)
    with pytest.raises(TranscriptionError, match="Not enough memory"):
        transcribe.load_model("small")
    assert len(sleeps) == MEMORY_RETRIES - 1


# ---- the whole pipeline ------------------------------------------------------------------

class FakeModel:
    """Stands in for ``WhisperModel``: one segment per call (plus a blank one that must be dropped)."""

    def __init__(self, label="run", failures=None):
        self.label = label
        self.failures = failures or {}  # call number -> exception to raise
        self.calls: list[tuple[np.ndarray, dict]] = []

    def transcribe(self, audio, **options):
        self.calls.append((audio, options))
        number = len(self.calls)
        if number in self.failures:
            raise self.failures[number]
        metrics = {"avg_logprob": -0.2, "no_speech_prob": 0.01, "compression_ratio": 1.1}
        segments = [
            SimpleNamespace(start=0.5, end=1.5, text=f" {self.label} chunk {number} ", **metrics),
            SimpleNamespace(start=2.0, end=2.5, text="   ", **metrics),
        ]
        info = SimpleNamespace(language="pt", language_probability=0.97, duration_after_vad=1.5)
        return iter(segments), info


@pytest.fixture
def pipeline(monkeypatch):
    """A 70 s media file whose audio is silence, a fake model and no ffmpeg."""
    state = SimpleNamespace(duration=70.0, audio_seconds=None, model=FakeModel(), extractions=[])

    def extract_audio(media, wav_path, start=0.0, end=None, ffmpeg=None):
        state.extractions.append((start, end))
        seconds = state.audio_seconds
        if seconds is None:
            seconds = (end if end is not None else state.duration) - start
        return write_wav(wav_path, seconds)

    monkeypatch.setattr(transcribe, "find_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(transcribe, "probe_duration", lambda media, ffmpeg=None: state.duration)
    monkeypatch.setattr(transcribe, "extract_audio", extract_audio)
    monkeypatch.setattr(transcribe, "load_model", lambda *args, **kwargs: state.model)
    return state


@pytest.fixture
def media(tmp_path) -> Path:
    path = tmp_path / "talk.mp4"
    path.write_bytes(b"not really a video")
    return path


def read_meta(result: TranscriptionResult) -> dict:
    return json.loads(Path(result.files["json"]).read_text(encoding="utf-8"))


def test_transcribes_in_chunks_and_writes_every_output(pipeline, media, tmp_path):
    pipeline.model = FakeModel("olá")
    progress: list[tuple[float, float]] = []
    status: list[str] = []
    result = transcribe_media(media, tmp_path / "out", chunk_seconds=30,
                              progress_callback=lambda done, total: progress.append((done, total)),
                              status_callback=status.append)

    meta = read_meta(result)
    chunks = meta["chunks"]
    assert len(chunks) >= 2
    assert [s.text for s in result.segments] == [f"olá chunk {n}" for n in range(1, len(chunks) + 1)]
    # Timestamps are absolute: chunk offset + the segment start inside the chunk.
    assert [s.start for s in result.segments] == pytest.approx([begin + 0.5 for begin, _ in chunks])

    assert sorted(result.files) == ["json", "srt", "txt"]
    assert all(Path(path).is_file() for path in result.files.values())
    assert Path(result.files["txt"]).read_text(encoding="utf-8").splitlines()[0] == "[00:00:00] olá chunk 1"
    assert not (tmp_path / "out" / "talk.16k.wav").exists()

    assert (meta["complete"], meta["language"], meta["model"], meta["resumed_from"]) == (True, "pt", "small", None)
    assert meta["duration"] == 70.0 and meta["processed_until"] == pytest.approx(70.0)
    assert meta["window"] == {"start": 0.0, "end": 70.0}
    assert result.audio_duration == pytest.approx(70.0)
    assert result.speech_duration == pytest.approx(1.5 * len(chunks))
    assert progress[-1] == (pytest.approx(70.0), pytest.approx(70.0))
    assert any("Extracting audio" in message for message in status)


def test_model_receives_normalised_audio_and_decoding_options(pipeline, media, tmp_path):
    transcribe_media(media, tmp_path / "out", chunk_seconds=0)
    ((audio, options),) = pipeline.model.calls
    assert audio.dtype == np.float32 and len(audio) == 70 * SAMPLE_RATE
    assert options == {
        "language": "pt", "task": "transcribe", "beam_size": 5, "vad_filter": True,
        "condition_on_previous_text": False, "initial_prompt": None, "hotwords": None,
    }


def test_prompt_is_an_initial_prompt_or_hotwords(pipeline, media, tmp_path):
    transcribe_media(media, tmp_path / "a", chunk_seconds=0, initial_prompt="  IBS, CBS  ", language="auto")
    transcribe_media(media, tmp_path / "b", chunk_seconds=0, initial_prompt="IBS, CBS", carry_prompt=True)
    (_, first), (_, second) = pipeline.model.calls
    assert (first["initial_prompt"], first["hotwords"], first["language"]) == ("IBS, CBS", None, None)
    assert (second["initial_prompt"], second["hotwords"]) == (None, "IBS, CBS")


def test_window_limits_the_audio_but_keeps_absolute_timestamps(pipeline, media, tmp_path):
    result = transcribe_media(media, tmp_path / "out", start="0:10", end=40, chunk_seconds=0)
    assert pipeline.extractions == [(10.0, 40.0)]
    assert (result.window_start, result.window_end) == (10.0, 40.0)
    assert [s.start for s in result.segments] == [10.5]


def test_end_is_clipped_to_the_media_duration(pipeline, media, tmp_path):
    result = transcribe_media(media, tmp_path / "out", end=500, chunk_seconds=0)
    assert pipeline.extractions == [(0.0, 70.0)]
    assert result.window_end == 70.0


def test_output_name_and_audio_can_be_kept(pipeline, media, tmp_path):
    out = tmp_path / "out"
    result = transcribe_media(media, out, chunk_seconds=0, output_name="meeting", keep_audio=True)
    assert Path(result.files["txt"]) == out / "meeting.txt"
    assert (out / "meeting.16k.wav").is_file()


def test_a_failed_run_can_be_resumed(pipeline, media, tmp_path):
    out = tmp_path / "out"
    pipeline.model = FakeModel("first", failures={2: RuntimeError("decoder exploded")})
    with pytest.raises(TranscriptionError, match="decoder exploded.*rerun with --resume"):
        transcribe_media(media, out, chunk_seconds=30)

    interrupted = json.loads((out / "talk.json").read_text(encoding="utf-8"))
    assert interrupted["complete"] is False
    assert [s["text"] for s in interrupted["segments"]] == ["first chunk 1"]
    resumed_from = interrupted["processed_until"]
    assert 0 < resumed_from < 70

    pipeline.model = FakeModel("second")
    result = transcribe_media(media, out, chunk_seconds=30, resume=True)
    assert [start for start, _ in pipeline.extractions[1:]] == [resumed_from]  # only the missing part is extracted
    meta = read_meta(result)
    assert meta["complete"] is True and meta["resumed_from"] == resumed_from
    assert [s.text for s in result.segments][0] == "first chunk 1"  # the saved part is kept
    assert [s.text for s in result.segments][1:] == [f"second chunk {n}" for n in range(1, len(result.segments))]
    assert result.segments[1].start == pytest.approx(resumed_from + 0.5)


def test_resume_without_a_previous_run_starts_from_scratch(pipeline, media, tmp_path):
    result = transcribe_media(media, tmp_path / "out", chunk_seconds=0, resume=True)
    assert read_meta(result)["complete"] is True


def test_resume_refuses_a_complete_transcript(pipeline, media, tmp_path):
    transcribe_media(media, tmp_path / "out", chunk_seconds=0)
    with pytest.raises(TranscriptionError, match="already complete"):
        transcribe_media(media, tmp_path / "out", chunk_seconds=0, resume=True)


def test_resume_refuses_another_model(pipeline, media, tmp_path):
    out = tmp_path / "out"
    pipeline.model = FakeModel(failures={2: RuntimeError("decoder exploded")})  # chunk 1 is saved first
    with pytest.raises(TranscriptionError):
        transcribe_media(media, out, chunk_seconds=30, model="small")
    with pytest.raises(TranscriptionError, match="another media/model"):
        transcribe_media(media, out, chunk_seconds=30, model="tiny", resume=True)


def test_allocation_failures_are_retried_per_chunk(pipeline, media, tmp_path, sleeps):
    pipeline.model = FakeModel(failures={1: RuntimeError("mkl_malloc: failed to allocate memory")})
    result = transcribe_media(media, tmp_path / "out", chunk_seconds=0)
    assert sleeps == [MEMORY_RETRY_WAIT]
    assert len(result.segments) == 1


def test_start_beyond_the_media_is_rejected(pipeline, media, tmp_path):
    with pytest.raises(TranscriptionError, match="beyond the media duration"):
        transcribe_media(media, tmp_path / "out", start=100)


def test_media_without_audio_is_rejected(pipeline, media, tmp_path):
    pipeline.audio_seconds = 0.05
    with pytest.raises(TranscriptionError, match="No audio extracted"):
        transcribe_media(media, tmp_path / "out", chunk_seconds=0)


@pytest.mark.parametrize("kwargs, message", [
    ({"start": 10, "end": 5}, "must be greater than start"),
    ({"beam_size": 0}, "beam_size"),
    ({"cpu_threads": -1}, "cpu_threads"),
    ({"chunk_seconds": 10}, "chunk_seconds"),
    ({"start": "1:75"}, "Invalid time"),
])
def test_invalid_arguments_are_rejected_before_any_work(media, tmp_path, kwargs, message):
    with pytest.raises(TranscriptionError, match=message):
        transcribe_media(media, tmp_path / "out", **kwargs)


def test_missing_media_is_rejected(tmp_path):
    with pytest.raises(TranscriptionError, match="Media file not found"):
        transcribe_media(tmp_path / "missing.mp4", tmp_path / "out")


def test_output_folder_that_cannot_be_created_is_rejected(media, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("occupied", encoding="utf-8")
    with pytest.raises(TranscriptionError, match="Cannot create output directory"):
        transcribe_media(media, blocker / "out")


# ---- command line ---------------------------------------------------------------------------

@pytest.fixture
def cli_run(monkeypatch, user_dirs):
    """``video-transcribe`` with the pipeline replaced; returns the captured keyword arguments."""
    monkeypatch.setenv("HF_HUB_DISABLE_XET", "1")  # main() sets it; keep the test process clean
    captured: dict = {}
    result = TranscriptionResult(
        media="talk.mp4", output_dir="out", files={"txt": "out/talk.txt"}, model="small", language="pt",
        language_probability=0.9, duration=10.0, window_start=0.0, window_end=10.0, audio_duration=10.0,
        speech_duration=8.0, segments=[TranscriptSegment(0, 1, "oi", avg_logprob=-2.0)],
        timings={"transcribe": 2.0},
    )

    def fake_transcribe_media(media, output_dir, **kwargs):
        captured.update(kwargs, media=media, output_dir=output_dir)
        return result

    monkeypatch.setattr(transcribe, "transcribe_media", fake_transcribe_media)
    return captured


def test_main_prints_a_summary_and_uses_the_documents_folder(cli_run, user_dirs, capsys):
    assert transcribe.main(["talk.mp4"]) == 0
    out = capsys.readouterr().out
    assert "Transcribed 10.0s of audio (8.0s speech) in 2.0s = 5.00x real time" in out
    assert "1 segments, 1 low-confidence" in out
    assert "txt: out/talk.txt" in out
    assert cli_run["output_dir"] == user_dirs / "Documents" / "frame-extractor" / "transcripts"
    assert (cli_run["model"], cli_run["language"], cli_run["chunk_seconds"]) == ("small", "pt", 300.0)


def test_main_passes_every_option_through(cli_run, tmp_path):
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("Termos: IBS", encoding="utf-8-sig")
    argv = ["talk.mp4", "-o", str(tmp_path), "--name", "n", "-m", "tiny", "-l", "auto", "--start", "1:00",
            "--end", "2:00", "-b", "3", "--prompt-file", str(prompt_file), "--carry-prompt", "--no-vad",
            "--device", "cpu", "--compute-type", "float32", "-t", "2", "--chunk-seconds", "60", "--keep-audio",
            "--offline", "--resume"]
    assert transcribe.main(argv) == 0
    assert cli_run == {
        "media": "talk.mp4", "output_dir": str(tmp_path), "model": "tiny", "language": "auto", "start": "1:00",
        "end": "2:00", "beam_size": 3, "initial_prompt": "Termos: IBS", "carry_prompt": True, "vad_filter": False,
        "device": "cpu", "compute_type": "float32", "cpu_threads": 2, "chunk_seconds": 60.0, "output_name": "n",
        "keep_audio": True, "local_files_only": True, "resume": True,
        "progress_callback": cli_run["progress_callback"], "status_callback": cli_run["status_callback"],
    }


def test_main_reports_an_unreadable_prompt_file(cli_run, tmp_path, capsys):
    assert transcribe.main(["talk.mp4", "--prompt-file", str(tmp_path / "missing.txt")]) == 2
    assert "cannot read prompt file" in capsys.readouterr().err
    assert "media" not in cli_run


@pytest.mark.parametrize("error, code", [
    (TranscriptionSetupError("ffmpeg not found"), 2),
    (TranscriptionError("decoder exploded"), 1),
    (KeyboardInterrupt(), 130),
])
def test_main_exit_codes(cli_run, monkeypatch, capsys, error, code):
    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(transcribe, "transcribe_media", fail)
    assert transcribe.main(["talk.mp4"]) == code
    assert capsys.readouterr().err.strip()


def test_main_defaults_match_the_documentation():
    args = transcribe.build_parser().parse_args(["talk.mp4"])
    assert (args.model, args.language, args.chunk_seconds, args.device, args.compute_type) == (
        "small", "pt", 300.0, "cpu", "int8")
    assert (args.offline, args.resume, args.no_vad, args.keep_audio) == (False, False, False, False)


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as excinfo:
        transcribe.build_parser().parse_args(["--version"])
    assert excinfo.value.code == 0
    assert capsys.readouterr().out.strip() == f"video-transcribe {frame_extractor.__version__}"
