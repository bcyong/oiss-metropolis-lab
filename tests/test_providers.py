"""Picking an ONNX Runtime execution provider: cpu, coreml on a Mac, cuda or cuda:<gpu> on an NVIDIA GPU."""

import argparse

import onnxruntime as ort
import pytest

from lab.detectors import ProviderUnavailable, check_session, parse_provider, provider_arg, providers_for


def test_a_provider_names_a_gpu_only_for_cuda():
    assert parse_provider("cpu") == ("cpu", 0)
    assert parse_provider("cuda") == ("cuda", 0)
    assert parse_provider("cuda:1") == ("cuda", 1)
    for bad in ("gpu", "coreml:1", "cuda:one", "cpu:0", ""):
        with pytest.raises(ValueError):
            parse_provider(bad)
    with pytest.raises(argparse.ArgumentTypeError):
        provider_arg("gpu")
    assert provider_arg("cuda:2") == "cuda:2"


def test_the_cpu_is_always_there():
    assert providers_for("cpu") == ["CPUExecutionProvider"]


@pytest.mark.parametrize("provider", ["coreml", "cuda:1"])
def test_a_missing_provider_is_an_error_not_the_cpu(provider, monkeypatch):
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    with pytest.raises(ProviderUnavailable, match="uv sync --extra cuda" if provider.startswith("cuda") else "Core ML"):
        providers_for(provider)


def test_cuda_takes_the_gpu_asked_for(monkeypatch):
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(ort, "preload_dlls", lambda **_: None, raising=False)
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    assert providers_for("cuda:1") == [("CUDAExecutionProvider", {"device_id": 1}), "CPUExecutionProvider"]
    import os

    assert os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"  # GPU 1 is nvidia-smi's GPU 1


def test_a_session_that_fell_back_to_the_cpu_is_an_error():
    class Session:
        def get_providers(self):
            return ["CPUExecutionProvider"]

    check_session(Session(), "cpu")
    with pytest.raises(ProviderUnavailable, match="didn't start"):
        check_session(Session(), "cuda")
