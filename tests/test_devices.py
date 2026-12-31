import sys
from types import SimpleNamespace

import pytest

from paper_soccer.agents import make_agent
from paper_soccer.training.devices import resolve_device
from paper_soccer.training.train_config import TrainConfig


def mock_torch(monkeypatch, cuda=False, mps=False):

    torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: cuda,
        ),
        backends=SimpleNamespace(
            mps=SimpleNamespace(
                is_available=lambda: mps,
            ),
        ),
    )

    monkeypatch.setitem(sys.modules, "torch", torch)


def test_cpu_does_not_require_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)

    assert resolve_device("cpu") == "cpu"
    assert resolve_device("auto") == "cpu"


def test_cuda_selection(monkeypatch):
    mock_torch(monkeypatch, cuda=True)

    assert resolve_device(
        "cuda",
        allow_cuda=True,
    ) == "cuda"


def test_mps_selection(monkeypatch):
    mock_torch(monkeypatch, mps=True)

    assert resolve_device(
        "mps",
        allow_mps=True,
    ) == "mps"


def test_auto_prefers_cuda(monkeypatch):
    mock_torch(monkeypatch, cuda=True, mps=True)

    assert resolve_device(
        "auto",
        allow_cuda=True,
        allow_mps=True,
    ) == "cuda"


def test_auto_falls_back_to_mps(monkeypatch):
    mock_torch(monkeypatch, cuda=False, mps=True)

    assert resolve_device(
        "auto",
        allow_cuda=True,
        allow_mps=True,
    ) == "mps"


def test_auto_falls_back_to_cpu(monkeypatch):
    mock_torch(monkeypatch)

    assert resolve_device(
        "auto",
        allow_cuda=True,
        allow_mps=True,
    ) == "cpu"


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_unavailable_explicit_device(monkeypatch, device):
    mock_torch(monkeypatch)

    with pytest.raises(RuntimeError, match="not available"):
        resolve_device(
            device,
            allow_cuda=True,
            allow_mps=True,
        )


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_tabular_rejects_accelerator(device):

    with pytest.raises(ValueError, match="does not support"):
        make_agent(
            TrainConfig(device=device)
        )


def test_invalid_device():

    with pytest.raises(ValueError, match="Unknown device"):
        resolve_device("invalid")