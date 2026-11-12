from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

ROOT = Path(__file__).resolve().parents[1]


def _model(path: Path, delta: float, ids: "torch.Tensor") -> None:
    path.mkdir(parents=True)
    base = torch.arange(12, dtype=torch.float32).reshape(3, 4).half()
    safetensors_torch.save_file({"a.weight": (base + delta).half(), "b.weight": base.clone(), "ids": ids}, str(path / "model-00001.safetensors"), metadata={"format": "pt"})
    (path / "config.json").write_text("{}")


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "soup.py"), *args], capture_output=True, text=True)


def test_soup_averages_differing_tensors_and_copies_equal_ones(tmp_path):
    ids = torch.arange(5)
    _model(tmp_path / "m1", 1.0, ids)
    _model(tmp_path / "m2", 3.0, ids)
    r = _run("--models", str(tmp_path / "m1"), str(tmp_path / "m2"), "--out", str(tmp_path / "out"))
    assert r.returncode == 0, r.stderr
    out = safetensors_torch.load_file(str(tmp_path / "out" / "model-00001.safetensors"))
    base = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    assert out["a.weight"].dtype == torch.float16
    assert torch.allclose(out["a.weight"].float(), base + 2.0)
    assert torch.equal(out["b.weight"].float(), base)
    assert torch.equal(out["ids"], ids)
    assert (tmp_path / "out" / "config.json").exists()


def test_soup_refuses_identical_models_and_existing_output(tmp_path):
    ids = torch.arange(5)
    _model(tmp_path / "m1", 1.0, ids)
    _model(tmp_path / "m2", 1.0, ids)
    r = _run("--models", str(tmp_path / "m1"), str(tmp_path / "m2"), "--out", str(tmp_path / "o1"))
    assert r.returncode != 0 and "identical" in r.stderr
    _model(tmp_path / "m3", 2.0, ids)
    assert _run("--models", str(tmp_path / "m1"), str(tmp_path / "m3"), "--out", str(tmp_path / "o2")).returncode == 0
    assert _run("--models", str(tmp_path / "m1"), str(tmp_path / "m3"), "--out", str(tmp_path / "o2")).returncode != 0
