"""
Tests for IndexTTS-2.5 batched inference and speed / duration control.

Run with:
    uv run --extra test pytest tests/test_batch_speed.py -v -m "not gpu"
"""
from pathlib import Path

import pytest

pytest.importorskip("torch")

CHECKPOINTS_25_DIR = Path("checkpoints_25")
CONFIG_25_PATH = CHECKPOINTS_25_DIR / "config.yaml"

SR = 22050
HOP = 256


def _cls():
    from indextts.infer_v2_5 import IndexTTS2
    return IndexTTS2


# -- speed / duration_factor ---------------------------------------------------

def test_speed_folds_into_duration_factor():
    f = _cls()._effective_duration_factor
    assert f(1.0, 1.0) == 1.0
    assert f(1.0, 2.0) == 0.5
    assert f(1.5, 1.5) == 1.0
    assert f(None, None) == 1.0


@pytest.mark.parametrize("duration_factor,speed", [(1.0, 0), (1.0, -1), (0, 1.0)])
def test_speed_rejects_non_positive_values(duration_factor, speed):
    with pytest.raises(ValueError):
        _cls()._effective_duration_factor(duration_factor, speed)


# -- per-item broadcasting -----------------------------------------------------

def test_broadcast_repeats_scalars_and_checks_lists():
    b = _cls()._broadcast
    assert b("a.wav", 3, "x") == ["a.wav"] * 3
    assert b(None, 2, "x") == [None, None]
    assert b([1, 2], 2, "x") == [1, 2]
    with pytest.raises(ValueError, match="2 entries but the batch has 3"):
        b([1, 2], 3, "x")


def test_broadcast_accepts_tensors():
    import torch
    b = _cls()._broadcast
    assert b(torch.tensor([1000.0, 2000.0]), 2, "x") == [1000.0, 2000.0]
    assert b(torch.tensor(1.5), 2, "x") == [1.5, 1.5]


# -- duration planning ---------------------------------------------------------

def _plan(base, seg_item, factors, targets, silence=200):
    return _cls()._plan_segment_frames(base, seg_item, factors, targets, silence, SR, HOP)


def test_plan_without_target_uses_duration_factor():
    frames = _plan([100.0, 200.0, 50.0], [0, 0, 1], [1.0, 0.5], [None, None])
    assert frames == [100, 200, 25]


def test_plan_matches_upstream_rounding():
    # upstream: int(S_infer.shape[1] * 1.72 * duration_factor)
    base = 37 * 1.72
    assert _plan([base], [0], [1.3], [None]) == [int(37 * 1.72 * 1.3)]


def test_plan_hits_target_length_exactly_including_silence():
    base = [123.4, 77.7, 301.2]
    seg_item = [0, 0, 0]
    target_ms = 9000
    silence_ms = 200
    frames = _plan(base, seg_item, [1.0], [target_ms], silence=silence_ms)

    speech_samples = sum(frames) * HOP
    silence_samples = 2 * int(SR * silence_ms / 1000)
    total_ms = (speech_samples + silence_samples) / SR * 1000
    assert abs(total_ms - target_ms) < HOP / SR * 1000  # within one mel frame

    # the stretch keeps the segments' relative lengths
    ratio = frames[0] / base[0]
    for f, b in zip(frames, base):
        assert abs(f / b - ratio) < 0.02


def test_plan_targets_are_per_item():
    base = [200.0, 200.0, 200.0]
    seg_item = [0, 1, 1]
    frames = _plan(base, seg_item, [1.0, 1.0], [None, 5000], silence=0)
    assert frames[0] == 200  # item 0 untouched
    assert abs(sum(frames[1:]) * HOP / SR * 1000 - 5000) < HOP / SR * 1000


def test_plan_target_overrides_speed():
    a = _plan([300.0], [0], [0.5], [3000], silence=0)
    b = _plan([300.0], [0], [2.0], [3000], silence=0)
    assert a == b


def test_plan_warns_on_extreme_stretch():
    with pytest.warns(RuntimeWarning, match="speed change"):
        _plan([100.0], [0], [1.0], [100_000], silence=0)


# -- infer() routing -----------------------------------------------------------

def _routing_stub(monkeypatch):
    cls = _cls()
    obj = cls.__new__(cls)
    obj.low_vram = False
    calls = {}

    def fake_batch(self, spk, texts, outs, langs, **kwargs):
        calls["batch"] = (spk, texts, outs, langs, kwargs)
        return ["out.wav"]

    def fake_generator(self, *args, **kwargs):
        calls["generator"] = (args, kwargs)
        yield "out.wav"

    monkeypatch.setattr(cls, "infer_batch", fake_batch)
    monkeypatch.setattr(cls, "infer_generator", fake_generator)
    return obj, calls


def test_infer_with_target_length_routes_to_batch(monkeypatch):
    obj, calls = _routing_stub(monkeypatch)
    assert obj.infer("spk.wav", "hello", "out.wav", "en", target_length_ms=4000, speed=1.2) == "out.wav"
    spk, texts, outs, langs, kwargs = calls["batch"]
    assert (spk, texts, outs, langs) == (["spk.wav"], ["hello"], ["out.wav"], "en")
    assert kwargs["target_length_ms"] == 4000
    assert kwargs["emo_vectors"] == [None]
    assert "generator" not in calls


def test_infer_with_speed_only_keeps_upstream_path(monkeypatch):
    obj, calls = _routing_stub(monkeypatch)
    obj.infer("spk.wav", "hello", "out.wav", "en", speed=2.0, duration_factor=1.5)
    assert "batch" not in calls
    assert calls["generator"][1]["duration_factor"] == 0.75


def test_infer_rejects_target_length_with_streaming(monkeypatch):
    obj, _ = _routing_stub(monkeypatch)
    with pytest.raises(ValueError):
        obj.infer("spk.wav", "hello", None, "en", target_length_ms=1000, stream_return=True)


# -- end to end (needs checkpoints + GPU) ---------------------------------------

@pytest.fixture(scope="module")
def tts_model_25():
    if not CONFIG_25_PATH.exists():
        pytest.skip(f"Checkpoints not found at {CHECKPOINTS_25_DIR}")
    return _cls()(cfg_path=str(CONFIG_25_PATH), model_dir=str(CHECKPOINTS_25_DIR), use_bf16=True)


@pytest.fixture(scope="module")
def prompt_wav():
    from indextts.utils.examples_downloader import ensure_test_sample_available
    return ensure_test_sample_available()


@pytest.mark.gpu
def test_25_infer_batch(tts_model_25, prompt_wav, tmp_path):
    import torchaudio

    texts = ["大家好，这是一段测试语音。", "There is a vehicle arriving in dock number 7?"]
    outs = [str(tmp_path / "a.wav"), str(tmp_path / "b.wav")]
    result = tts_model_25.infer_batch(
        prompt_wav, texts, outs, ["zh", "en"],
        speed=[1.0, 1.2],
        target_length_ms=[4000, None],
    )
    assert result == outs
    info = torchaudio.info(outs[0])
    assert abs(info.num_frames / info.sample_rate * 1000 - 4000) < 50
    assert Path(outs[1]).stat().st_size > 1000


@pytest.mark.gpu
def test_25_infer_batch_returns_audio_without_paths(tts_model_25, prompt_wav):
    result = tts_model_25.infer_batch(prompt_wav, ["你好。", "Hello."], None, ["zh", "en"])
    assert len(result) == 2
    for sr, data in result:
        assert sr == 22050 and data.shape[0] > 0


@pytest.mark.gpu
def test_25_infer_target_length(tts_model_25, prompt_wav, tmp_path):
    import torchaudio

    out = tmp_path / "t.wav"
    tts_model_25.infer(prompt_wav, "今天天气真好，心情特别愉快！", str(out), "zh", target_length_ms=3000)
    info = torchaudio.info(str(out))
    assert abs(info.num_frames / info.sample_rate * 1000 - 3000) < 50
