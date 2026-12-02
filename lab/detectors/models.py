"""The two PeopleNet models from NVIDIA's TAO model zoo, run with ONNX Runtime.

DeepStream's nvinfer plugin normally hides three steps: preprocessing, the network, and
decoding its raw tensors into boxes. Here each is explicit. Tensor names are read from
the model file rather than assumed, and `python -m lab.detectors inspect` prints them, which
is what Netron would show.

Models are downloaded by `python -m lab.detectors.fetch` into models/<key>/ (git ignores it,
since NGC's license covers redistribution). A labels file next to the .onnx sets the
class order; PeopleNet's own labels.txt lists person, bag, face.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .boxes import Detection
from .peoplenet import LABELS as PEOPLENET_LABELS
from .peoplenet import GridDecoder
from .portable import SUFFIX
from .preprocess import IMAGENET_MEAN, IMAGENET_STD, Preprocess, to_tensor
from .transformer import QueryDecoder

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"  # shared by every exercise

PROVIDERS = {
    "cpu": ["CPUExecutionProvider"],
    "coreml": ["CoreMLExecutionProvider", "CPUExecutionProvider"],
    "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
}
# Core ML's newer ML Program format covers more operations than the default NeuralNetwork one,
# and ALL lets Core ML pick the Neural Engine, GPU or CPU for each part it takes.
COREML_OPTIONS = {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"}
SETUP = {
    "coreml": "Core ML comes with ONNX Runtime on a Mac; on other machines use --provider cpu or cuda",
    "cuda": "on Linux with an NVIDIA GPU, install the CUDA libraries with: uv sync --extra cuda",
}


class ProviderUnavailable(RuntimeError):
    """The execution provider asked for isn't installed, or couldn't load, on this machine."""


def parse_provider(provider: str) -> tuple[str, int]:
    """'cuda:1' is CUDA on GPU 1, numbered as nvidia-smi numbers them; a bare name means device 0."""
    key, _, device = provider.partition(":")
    if key not in PROVIDERS or (device and (key != "cuda" or not device.isdigit())):
        raise ValueError(f"unknown provider {provider!r}: use cpu, coreml, cuda or cuda:<gpu>")
    return key, int(device or 0)


PROVIDER_HELP = "cpu, coreml on a Mac, or cuda on an NVIDIA GPU (cuda:1 for nvidia-smi's GPU 1)"


def provider_arg(provider: str) -> str:
    """For argparse: a provider name, checked."""
    import argparse

    try:
        parse_provider(provider)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None
    return provider


def _load_cuda() -> None:
    """Number GPUs the way nvidia-smi does, and load the CUDA and cuDNN libraries the cuda extra installs."""
    import os

    import onnxruntime as ort

    # CUDA's default order is fastest first, so its GPU 0 needn't be nvidia-smi's GPU 0.
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls(directory="")  # from the nvidia-* wheels in this environment


def providers_for(provider: str) -> list:
    """ONNX Runtime's providers for cpu, coreml, cuda or cuda:<gpu>, with their options.

    Raises ProviderUnavailable when this machine doesn't have the provider, rather than quietly running on the CPU.
    """
    import onnxruntime as ort

    key, device = parse_provider(provider)
    if key == "cuda":
        _load_cuda()
    have = ort.get_available_providers()
    if PROVIDERS[key][0] not in have:
        raise ProviderUnavailable(
            f"{PROVIDERS[key][0]} isn't available here (this ONNX Runtime has {', '.join(have)}); {SETUP[key]}"
        )
    options = {"CoreMLExecutionProvider": COREML_OPTIONS, "CUDAExecutionProvider": {"device_id": device}}
    return [(p, options[p]) if p in options else p for p in PROVIDERS[key]]


def check_session(session, provider: str) -> None:
    """Raise when ONNX Runtime fell back to the CPU because the provider asked for couldn't start."""
    key, _ = parse_provider(provider)
    if PROVIDERS[key][0] not in session.get_providers():
        raise ProviderUnavailable(
            f"{PROVIDERS[key][0]} didn't start, so this would run on the CPU; ONNX Runtime's log above says why. {SETUP[key]}"
        )


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str  # as it goes in OISS provenance.model.name
    version: str  # the NGC version tag
    ngc: str  # org/team/model on NGC
    preprocess: Preprocess
    kind: str  # grid or queries
    default_labels: tuple[str, ...] | None

    @property
    def folder(self) -> Path:
        return MODELS_DIR / self.key

    @property
    def provenance(self) -> dict[str, str]:
        return {"name": self.name, "version": self.version}


SPECS = {
    "peoplenet": ModelSpec(
        key="peoplenet",
        name="PeopleNet",
        version="deployable_quantized_onnx_v2.6.3",
        ngc="nvidia/tao/peoplenet",
        preprocess=Preprocess(),
        kind="grid",
        default_labels=PEOPLENET_LABELS,
    ),
    "peoplenet-transformer": ModelSpec(
        key="peoplenet-transformer",
        name="PeopleNet Transformer v2",
        version="deployable_v1.0",
        ngc="nvidia/tao/peoplenet_transformer_v2",
        preprocess=Preprocess(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        kind="queries",
        # Its download has no labels file. PeopleNet Transformer finds PeopleNet's classes,
        # and TAO numbers them from 1 (class 0 unused), so the model has four outputs.
        default_labels=PEOPLENET_LABELS,
    ),
}


def find_onnx(spec: ModelSpec, folder: Path | None = None) -> Path:
    folder = folder or spec.folder
    found = sorted(folder.rglob("*.onnx")) if folder.exists() else []
    if not found:
        raise FileNotFoundError(
            f"no .onnx under {folder}. Run: uv run python -m lab.detectors.fetch {spec.key}"
        )
    # A portable rewrite (see portable.py) runs where the original's TensorRT layers can't;
    # the transformer ships op12 and op17 exports, and ONNX Runtime takes the newer one.
    found.sort(
        key=lambda p: (not p.name.endswith(SUFFIX), "op17" not in p.name, p.name)
    )
    return found[0]


def open_session(spec: ModelSpec, onnx_path: Path, opts=None, providers=None):
    """An ONNX Runtime session, or a clear next step when the file has TensorRT-only layers."""
    import onnxruntime as ort

    if opts is None:
        opts = ort.SessionOptions()
    opts.log_severity_level = 3  # errors only: ONNX Runtime warns about every partition it can't hand to Core ML
    try:
        return ort.InferenceSession(
            str(onnx_path), opts, providers=providers or ["CPUExecutionProvider"]
        )
    except Exception as e:  # ONNX Runtime raises its own error types
        if "_TRT" not in str(e):
            raise
        raise RuntimeError(
            f"{onnx_path.name} uses TensorRT-only layers, which ONNX Runtime can't run. Rewrite them into "
            f"standard ONNX once with: uv run --with onnx python -m lab.detectors portable {spec.key}"
        ) from None


def read_labels(spec: ModelSpec, onnx_path: Path) -> tuple[str, ...]:
    for f in sorted(onnx_path.parent.glob("*labels*.txt")):
        names = tuple(
            line.strip().lower() for line in f.read_text().splitlines() if line.strip()
        )
        if names:
            return names
    if spec.default_labels is None:
        raise FileNotFoundError(
            f"{spec.name} needs its labels file (one class per line, in output order) next to {onnx_path.name}. "
            "Its NGC download includes one; `python -m lab.detectors inspect` shows the class count."
        )
    return spec.default_labels


class Detector:
    """One model on one ONNX Runtime execution provider."""

    def __init__(
        self,
        spec: ModelSpec,
        provider: str = "cpu",
        onnx_path: Path | None = None,
        session=None,
        labels=None,
        threshold: float | None = None,
    ):
        """threshold, when given, replaces the model's default score cut-off for person."""
        self.spec = spec
        self.threshold = threshold
        if session is None:
            import onnxruntime as ort

            onnx_path = onnx_path or find_onnx(spec)
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            session = open_session(spec, onnx_path, opts, providers_for(provider))
            check_session(session, provider)
            labels = labels or read_labels(spec, onnx_path)
        self.session = session
        self.labels = tuple(labels or spec.default_labels or ())
        self.input = session.get_inputs()[0].name
        self.outputs = [o.name for o in session.get_outputs()]
        self.decode: Callable[[list[np.ndarray], tuple[int, int]], list[Detection]] = (
            self._decoder()
        )

    @property
    def providers(self) -> list[str]:
        return list(self.session.get_providers())

    def _decoder(self):
        shapes = {o.name: o.shape for o in self.session.get_outputs()}
        n = len(self.labels)
        if self.spec.kind == "grid":
            dec = GridDecoder(
                labels=self.labels,
                input_size=(self.spec.preprocess.width, self.spec.preprocess.height),
            )
            if self.threshold is not None:
                dec = replace(
                    dec, thresholds={**dec.thresholds, "person": self.threshold}
                )

            def channels(shape):
                return [s for s in shape if isinstance(s, int)]

            cov = next((k for k in shapes if "cov" in k.lower()), None) or next(
                k
                for k, s in shapes.items()
                if n in channels(s) and 4 * n not in channels(s)
            )
            bbox = next(k for k in shapes if k != cov)
            i_cov, i_bbox = self.outputs.index(cov), self.outputs.index(bbox)
            return lambda outs, size: dec.decode(outs[i_cov], outs[i_bbox], size)

        dec = QueryDecoder(labels=self.labels)
        if self.threshold is not None:
            dec = replace(dec, thresholds={**dec.thresholds, "person": self.threshold})
        logits = next((k for k in shapes if "logit" in k.lower()), None) or next(
            k for k, s in shapes.items() if s[-1] != 4
        )
        boxes = next(k for k in shapes if k != logits)
        i_l, i_b = self.outputs.index(logits), self.outputs.index(boxes)
        return lambda outs, size: dec.decode(outs[i_l], outs[i_b], size)

    def infer(self, image_bgr: np.ndarray) -> tuple[list[Detection], float]:
        """Boxes in the image's own pixels, and the network's run time in milliseconds."""
        tensor = to_tensor(image_bgr, self.spec.preprocess)
        t0 = time.perf_counter()
        outs = self.session.run(self.outputs, {self.input: tensor})
        ms = (time.perf_counter() - t0) * 1000
        h, w = image_bgr.shape[:2]
        return self.decode(outs, (w, h)), ms


def describe(spec: ModelSpec, onnx_path: Path | None = None) -> str:
    """What Netron would show: the model's inputs and outputs, plus labels and providers."""
    import onnxruntime as ort

    onnx_path = onnx_path or find_onnx(spec)
    sess = open_session(spec, onnx_path)
    lines = [f"{spec.name} {spec.version}", f"  file: {onnx_path}"]
    for kind, items in (("input", sess.get_inputs()), ("output", sess.get_outputs())):
        for t in items:
            lines.append(f"  {kind:6} {t.name:28} {t.type:16} {t.shape}")
    try:
        lines.append(f"  labels: {', '.join(read_labels(spec, onnx_path))}")
    except FileNotFoundError as e:
        lines.append(f"  labels: {e}")
    lines.append(
        f"  providers on this machine: {', '.join(ort.get_available_providers())}"
    )
    return "\n".join(lines)
