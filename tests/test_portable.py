"""The rewrite of TensorRT's deformable attention plugin computes what the plugin does."""

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper, numpy_helper

from lab.detectors.portable import PLUGIN, make_portable, reference

N, M, D, P = 1, 2, 3, 4
# The newest onnx writes an IR version older ONNX Runtimes refuse, such as 1.26 on Linux for CUDA 12. TAO's
# exports use IR 9 or earlier, so the test models do too.
IR_VERSION = 9
LEVELS = [(4, 5), (2, 3)]
S = sum(h * w for h, w in LEVELS)
LQ = 6


def plugin_model(
    tmp_path,
    *,
    matmul_after: bool,
    shapes_from_graph: bool,
    double_locations: bool = False,
    opset: int = 17,
):
    """A tiny model with one plugin node, fed by inputs so the test can set every tensor."""
    image = helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 8, 10])
    ins = [
        helper.make_tensor_value_info("value", TensorProto.FLOAT, [N, S, M, D]),
        helper.make_tensor_value_info(
            "loc",
            TensorProto.DOUBLE if double_locations else TensorProto.FLOAT,
            [N, LQ, M, len(LEVELS), P, 2],
        ),
        helper.make_tensor_value_info(
            "att", TensorProto.FLOAT, [N, LQ, M, len(LEVELS), P]
        ),
    ]
    shapes = np.array(LEVELS, np.int64)
    starts = np.array([0, LEVELS[0][0] * LEVELS[0][1]], np.int64)
    nodes, inits = [], [numpy_helper.from_array(starts, "starts")]
    if shapes_from_graph:  # computed from the image's size, as a real export does
        nodes += [
            helper.make_node("Shape", ["image"], ["ishape"]),
            helper.make_node("Slice", ["ishape", "s2", "s4"], ["hw"]),  # 8, 10
            helper.make_node("Div", ["hw", "two"], ["hw2"]),  # 4, 5
            helper.make_node("Sub", ["hw", "fix"], ["hw4"]),  # 2, 3 (8-6, 10-7)
            helper.make_node("Concat", ["hw2", "hw4"], ["flat"], axis=0),
            helper.make_node("Reshape", ["flat", "lx2"], ["shapes"]),
        ]
        inits += [
            numpy_helper.from_array(np.array([2], np.int64), "s2"),
            numpy_helper.from_array(np.array([4], np.int64), "s4"),
            numpy_helper.from_array(np.array([2, 2], np.int64), "two"),
            numpy_helper.from_array(np.array([6, 7], np.int64), "fix"),
            numpy_helper.from_array(np.array([2, 2], np.int64), "lx2"),
        ]
    else:
        inits.append(numpy_helper.from_array(shapes, "shapes"))
    nodes.append(
        helper.make_node(
            PLUGIN,
            ["value", "shapes", "starts", "loc", "att"],
            ["attn"],
            domain="nvidia",
        )
    )
    if matmul_after:
        inits.append(numpy_helper.from_array(np.eye(M * D, dtype=np.float32), "proj"))
        nodes.append(helper.make_node("MatMul", ["attn", "proj"], ["out"]))
    else:
        nodes.append(helper.make_node("Identity", ["attn"], ["out"]))
    graph = helper.make_graph(
        nodes,
        "g",
        [image, *ins],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, None)],
        inits,
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", opset),
            helper.make_opsetid("nvidia", 1),
        ],
        ir_version=IR_VERSION,
    )
    path = tmp_path / "dino.onnx"
    onnx.save(model, str(path))
    return path


def inputs(seed=0):
    rng = np.random.default_rng(seed)
    loc = rng.uniform(-0.1, 1.1, (N, LQ, M, len(LEVELS), P, 2)).astype(
        np.float32
    )  # some off the map
    return {
        "image": np.zeros((1, 3, 8, 10), np.float32),
        "value": rng.normal(size=(N, S, M, D)).astype(np.float32),
        "loc": loc,
        "att": rng.uniform(size=(N, LQ, M, len(LEVELS), P)).astype(np.float32),
    }


@pytest.mark.parametrize("matmul_after", [False, True])
@pytest.mark.parametrize("shapes_from_graph", [False, True])
@pytest.mark.parametrize("opset", [11, 17, 20])  # gathers before 16, GridSample from 16
def test_rewrite_matches_the_plugin(tmp_path, matmul_after, shapes_from_graph, opset):
    src = plugin_model(
        tmp_path,
        matmul_after=matmul_after,
        shapes_from_graph=shapes_from_graph,
        opset=opset,
    )
    dest = make_portable(src, input_shape=(1, 3, 8, 10), log=lambda *_: None)
    assert dest.name == "dino.portable.onnx"
    feeds = inputs()
    (out,) = ort.InferenceSession(str(dest), providers=["CPUExecutionProvider"]).run(
        None, feeds
    )
    want = reference(feeds["value"], np.array(LEVELS), feeds["loc"], feeds["att"])
    if matmul_after:
        want = want.reshape(N, LQ, M * D)
    assert out.shape == want.shape
    np.testing.assert_allclose(out, want, atol=1e-5)


def test_reference_matches_bilinear_sampling_at_a_pixel_center():
    value = np.arange(6, dtype=np.float32).reshape(
        1, 6, 1, 1
    )  # a 2 x 3 map: 0 1 2 / 3 4 5
    loc = np.array([1.5 / 3, 0.5 / 2], np.float32).reshape(
        1, 1, 1, 1, 1, 2
    )  # pixel (1, 0)
    att = np.ones((1, 1, 1, 1, 1), np.float32)
    assert reference(value, np.array([(2, 3)]), loc, att).item() == pytest.approx(1.0)
    loc[..., 0] = 2.0 / 3  # halfway between pixels 1 and 2
    assert reference(value, np.array([(2, 3)]), loc, att).item() == pytest.approx(1.5)


def test_a_model_without_the_plugin_is_left_alone(tmp_path):
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])
    g = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])],
        "g",
        [x],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
    )
    path = tmp_path / "plain.onnx"
    onnx.save(
        helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=IR_VERSION), str(path)
    )
    with pytest.raises(ValueError, match="already run"):
        make_portable(path)


def test_loading_the_original_names_the_rewrite_and_the_rewrite_is_preferred(tmp_path):
    from lab.detectors.models import SPECS, find_onnx, open_session

    spec = SPECS["peoplenet-transformer"]
    src = plugin_model(tmp_path, matmul_after=False, shapes_from_graph=False)
    with pytest.raises(
        RuntimeError, match="lab.detectors portable peoplenet-transformer"
    ):
        open_session(spec, src)
    make_portable(src, input_shape=(1, 3, 8, 10), log=lambda *_: None)
    assert find_onnx(spec, tmp_path).name == "dino.portable.onnx"


def test_rewrite_takes_64_bit_sampling_locations_as_taos_export_can(tmp_path):
    src = plugin_model(
        tmp_path, matmul_after=True, shapes_from_graph=True, double_locations=True
    )
    dest = make_portable(src, input_shape=(1, 3, 8, 10), log=lambda *_: None)
    feeds = inputs()
    want = reference(
        feeds["value"], np.array(LEVELS), feeds["loc"], feeds["att"]
    ).reshape(N, LQ, M * D)
    feeds["loc"] = feeds["loc"].astype(np.float64)
    (out,) = ort.InferenceSession(str(dest), providers=["CPUExecutionProvider"]).run(
        None, feeds
    )
    np.testing.assert_allclose(out, want, atol=1e-5)
