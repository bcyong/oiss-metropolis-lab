"""Make a TensorRT-only ONNX export run in ONNX Runtime, with Core ML, CUDA or the CPU.

TAO exports PeopleNet Transformer v2 for DeepStream, so its multi-scale deformable attention
(the heart of DINO, in every encoder and decoder layer) is a TensorRT plugin node,
`nvidia::MultiscaleDeformableAttnPlugin_TRT`. ONNX Runtime has no such op. This rewrites
each plugin node as ordinary ONNX ops that compute the same thing, so the rest of the model
runs unchanged, and saves the result beside the original as <name>.portable.onnx.

What the plugin computes (Deformable DETR, Zhu et al. 2021). For each query, head and
feature level it samples the value map at a few learned points, bilinearly, and sums the
samples weighted by learned attention weights. Its inputs:

  value                 N x S x M x D    every level's feature map, flattened and concatenated
  spatial_shapes        L x 2            each level's height and width
  level_start_index     L                where each level starts in S (follows from the shapes)
  sampling_locations    N x Lq x M x L x P x 2   x and y, 0 to 1 across the level
  attention_weights     N x Lq x M x L x P

and its output is N x Lq x M x D. Sampling follows PyTorch's grid_sample with
align_corners=False and zero padding, as Deformable DETR's reference code does: a location
x maps to pixel x * W - 0.5, and points off the map read as zero. Inputs are cast to 32-bit
floats first, since TAO's exports can pass some of them as 64-bit.

From opset 16 the rewrite samples each level with one GridSample, as the PyTorch original
does, which is several times faster on a CPU and a single op Core ML can take. Before 16 it
gathers the four neighbouring pixels of every point from the flattened value map instead,
with only Gather, arithmetic, MatMul and reshapes (opset 11 or later). The levels' heights
and widths are read from the model by running the part of the graph that computes them on
a blank 960x544 frame. The saved model takes one frame at a time (batch size 1), so every
shape is known when a session starts.

  uv run --with onnx python -m lab.detectors portable peoplenet-transformer
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

PLUGIN = "MultiscaleDeformableAttnPlugin_TRT"
SUFFIX = ".portable.onnx"


def portable_path(onnx_path: Path) -> Path:
    return onnx_path.with_name(onnx_path.name.removesuffix(".onnx") + SUFFIX)


def reference(value, shapes, locations, weights) -> np.ndarray:
    """What the plugin returns, one sample at a time, in plain NumPy (N x Lq x M x D)."""
    n, _, m, d = value.shape
    _, lq, _, levels, points, _ = locations.shape
    out = np.zeros((n, lq, m, d), np.float64)
    start = 0
    for lvl in range(levels):
        h, w = (int(v) for v in shapes[lvl])
        feat = value[:, start : start + h * w].reshape(n, h, w, m, d)
        start += h * w
        for b in range(n):
            for q in range(lq):
                for head in range(m):
                    for p in range(points):
                        x = locations[b, q, head, lvl, p, 0] * w - 0.5
                        y = locations[b, q, head, lvl, p, 1] * h - 0.5
                        x0, y0 = int(np.floor(x)), int(np.floor(y))
                        sample = np.zeros(d)
                        for cx, cy in (
                            (x0, y0),
                            (x0 + 1, y0),
                            (x0, y0 + 1),
                            (x0 + 1, y0 + 1),
                        ):
                            if 0 <= cx < w and 0 <= cy < h:
                                sample += (
                                    (1 - abs(x - cx))
                                    * (1 - abs(y - cy))
                                    * feat[b, cy, cx, head]
                                )
                        out[b, q, head] += weights[b, q, head, lvl, p] * sample
    return out.astype(np.float32)


@dataclass
class _Builder:
    """Adds nodes and constants with names that can't clash with the model's own."""

    prefix: str
    nodes: list
    inits: list
    count: int = 0

    def name(self, hint: str) -> str:
        self.count += 1
        return f"{self.prefix}/{hint}_{self.count}"

    def const(self, values, dtype, hint="c") -> str:
        from onnx import numpy_helper

        n = self.name(hint)
        self.inits.append(numpy_helper.from_array(np.asarray(values, dtype), n))
        return n

    def op(
        self, op_type: str, inputs: list[str], hint: str | None = None, **attrs
    ) -> str:
        from onnx import helper

        out = self.name(hint or op_type.lower())
        self.nodes.append(helper.make_node(op_type, inputs, [out], name=out, **attrs))
        return out

    def dim(
        self, shape: str, i: int
    ) -> str:  # one dimension of a Shape output, as [1] int64
        return self.op(
            "Slice",
            [
                shape,
                self.const([i], np.int64),
                self.const([i + 1], np.int64),
                self.const([0], np.int64),
            ],
            "dim",
        )


def _attention(
    b: _Builder,
    value,
    locations,
    weights,
    levels: list[tuple[int, int]],
    out,
    out_rank: int,
):
    """Nodes computing the plugin's output into tensor `out`."""
    from onnx import TensorProto, helper

    f32, i64 = np.float32, np.int64
    # TAO's export can hand the plugin 64-bit locations or weights (TensorRT casts them
    # itself), so the rewrite works in 32-bit floats throughout, like the plugin.
    value, locations, weights = (
        b.op("Cast", [t], "f32", to=TensorProto.FLOAT)
        for t in (value, locations, weights)
    )
    vshape = b.op("Shape", [value])
    n_, m_, d_ = b.dim(vshape, 0), b.dim(vshape, 2), b.dim(vshape, 3)
    zero, one = b.const([0], i64), b.const([1], i64)

    # Batch-and-head offsets into the flattened value map: (n * M + m) * HW, as N x M x 1 x 1 x 1.
    # 0 .. N*M-1 as a running count of ones: Core ML rejects the empty shape a Range would need.
    ones = b.op(
        "ConstantOfShape",
        [b.op("Mul", [n_, m_])],
        value=helper.make_tensor("one", TensorProto.INT64, [1], [1]),
    )
    heads = b.op("CumSum", [ones, b.const(0, i64)], exclusive=1)
    head_grid = b.op("Concat", [n_, m_, one, one, one], axis=0)

    total, start = None, 0
    for lvl, (h, w) in enumerate(levels):
        hw = h * w
        # value for this level, N x HW x M x D -> (N * M * HW) x D, head-major like grid_sample's input.
        v = b.op(
            "Slice", [value, b.const([start], i64), b.const([start + hw], i64), one]
        )
        v = b.op("Transpose", [v], perm=[0, 2, 1, 3])
        v = b.op("Reshape", [v, b.op("Concat", [b.const([-1], i64), d_], axis=0)])
        start += hw
        base = b.op("Reshape", [b.op("Mul", [heads, b.const(hw, i64)]), head_grid])

        # Sampling points for this level, N x Lq x M x L x P x 2 -> x and y, each N x M x Lq x P x 1.
        loc = b.op(
            "Slice",
            [
                locations,
                b.const([lvl], i64),
                b.const([lvl + 1], i64),
                b.const([3], i64),
            ],
        )
        loc = b.op("Reshape", [loc, b.const([0, 0, 0, -1, 2], i64)])
        loc = b.op("Transpose", [loc], perm=[0, 2, 1, 3, 4])
        last = b.const([4], i64)
        px = b.op(
            "Sub",
            [
                b.op("Mul", [b.op("Slice", [loc, zero, one, last]), b.const(w, f32)]),
                b.const(0.5, f32),
            ],
        )
        py = b.op(
            "Sub",
            [
                b.op(
                    "Mul",
                    [
                        b.op("Slice", [loc, one, b.const([2], i64), last]),
                        b.const(h, f32),
                    ],
                ),
                b.const(0.5, f32),
            ],
        )
        x0, y0 = b.op("Floor", [px]), b.op("Floor", [py])
        fx, fy = b.op("Sub", [px, x0]), b.op("Sub", [py, y0])

        sampled = None
        for dx in (0, 1):
            for dy in (0, 1):
                cx = b.op("Add", [x0, b.const(float(dx), f32)]) if dx else x0
                cy = b.op("Add", [y0, b.const(float(dy), f32)]) if dy else y0
                wx = fx if dx else b.op("Sub", [b.const(1.0, f32), fx])
                wy = fy if dy else b.op("Sub", [b.const(1.0, f32), fy])
                inside = b.op(
                    "And",
                    [
                        b.op(
                            "And",
                            [
                                b.op("Not", [b.op("Less", [cx, b.const(0.0, f32)])]),
                                b.op("Less", [cx, b.const(float(w), f32)]),
                            ],
                        ),
                        b.op(
                            "And",
                            [
                                b.op("Not", [b.op("Less", [cy, b.const(0.0, f32)])]),
                                b.op("Less", [cy, b.const(float(h), f32)]),
                            ],
                        ),
                    ],
                )
                weight = b.op(
                    "Mul",
                    [
                        b.op("Mul", [wx, wy]),
                        b.op("Cast", [inside], to=TensorProto.FLOAT),
                    ],
                )
                weight = b.op(
                    "Reshape",
                    [weight, b.op("Concat", [b.op("Shape", [weight]), one], axis=0)],
                )
                qx = b.op(
                    "Max",
                    [b.op("Min", [cx, b.const(float(w - 1), f32)]), b.const(0.0, f32)],
                )
                qy = b.op(
                    "Max",
                    [b.op("Min", [cy, b.const(float(h - 1), f32)]), b.const(0.0, f32)],
                )
                idx = b.op(
                    "Cast",
                    [b.op("Add", [b.op("Mul", [qy, b.const(float(w), f32)]), qx])],
                    to=TensorProto.INT64,
                )
                idx = b.op("Add", [idx, base])
                corner = b.op(
                    "Mul", [b.op("Gather", [v, idx], axis=0), weight]
                )  # N x M x Lq x P x 1 x D
                sampled = corner if sampled is None else b.op("Add", [sampled, corner])
        sampled = b.op(
            "Reshape", [sampled, b.const([0, 0, 0, 0, -1], i64)]
        )  # N x M x Lq x P x D

        att = b.op(
            "Slice",
            [weights, b.const([lvl], i64), b.const([lvl + 1], i64), b.const([3], i64)],
        )
        att = b.op("Transpose", [att], perm=[0, 2, 1, 3, 4])  # N x M x Lq x 1 x P
        part = b.op("MatMul", [att, sampled])  # N x M x Lq x 1 x D
        total = part if total is None else b.op("Add", [total, part])

    total = b.op("Reshape", [total, b.const([0, 0, 0, -1], i64)])
    total = b.op("Transpose", [total], perm=[0, 2, 1, 3])  # N x Lq x M x D
    target = [0, 0, 0, 0] if out_rank == 4 else [0, 0, -1]
    b.nodes.append(
        helper.make_node(
            "Reshape", [total, b.const(target, i64)], [out], name=b.name("out")
        )
    )


def _attention_grid(
    b: _Builder,
    value,
    locations,
    weights,
    levels: list[tuple[int, int]],
    out,
    out_rank: int,
    mode: str,
):
    """The same output with ONNX's GridSample, as the plugin's PyTorch original computes it.

    One GridSample per level replaces the four gathers and the arithmetic around them, so
    ONNX Runtime runs it as a single kernel and Core ML can take it whole.
    """
    from onnx import TensorProto, helper

    f32, i64 = np.float32, np.int64
    value, locations, weights = (
        b.op("Cast", [t], "f32", to=TensorProto.FLOAT)
        for t in (value, locations, weights)
    )
    vshape, lshape = b.op("Shape", [value]), b.op("Shape", [locations])
    n_, m_, d_ = b.dim(vshape, 0), b.dim(vshape, 2), b.dim(vshape, 3)
    lq_, p_ = b.dim(lshape, 1), b.dim(lshape, 4)
    rest, one = b.const([-1], i64), b.const([1], i64)

    total, start = None, 0
    for lvl, (h, w) in enumerate(levels):
        hw = h * w
        # value for this level, N x HW x M x D -> (N * M) x D x H x W, an image per head.
        v = b.op(
            "Slice", [value, b.const([start], i64), b.const([start + hw], i64), one]
        )
        start += hw
        v = b.op("Transpose", [v], perm=[0, 2, 3, 1])
        v = b.op(
            "Reshape", [v, b.op("Concat", [rest, d_, b.const([h, w], i64)], axis=0)]
        )

        # Sampling points, N x Lq x M x 1 x P x 2 -> (N * M) x Lq x P x 2, from 0..1 to -1..1.
        lvl_at = [b.const([lvl], i64), b.const([lvl + 1], i64), b.const([3], i64)]
        loc = b.op("Slice", [locations, *lvl_at])
        loc = b.op("Transpose", [loc], perm=[0, 2, 1, 3, 4, 5])
        loc = b.op(
            "Reshape", [loc, b.op("Concat", [rest, lq_, p_, b.const([2], i64)], axis=0)]
        )
        grid = b.op("Sub", [b.op("Mul", [loc, b.const(2.0, f32)]), b.const(1.0, f32)])
        sampled = b.op(  # (N * M) x D x Lq x P
            "GridSample",
            [v, grid],
            mode=mode,
            padding_mode="zeros",
            align_corners=0,
        )

        att = b.op("Slice", [weights, *lvl_at])  # N x Lq x M x 1 x P
        att = b.op("Transpose", [att], perm=[0, 2, 3, 1, 4])
        att = b.op("Reshape", [att, b.op("Concat", [rest, one, lq_, p_], axis=0)])
        part = b.op(  # (N * M) x D x Lq
            "ReduceSum", [b.op("Mul", [sampled, att]), b.const([3], i64)], keepdims=0
        )
        total = part if total is None else b.op("Add", [total, part])

    total = b.op("Reshape", [total, b.op("Concat", [n_, m_, d_, lq_], axis=0)])
    total = b.op("Transpose", [total], perm=[0, 3, 1, 2])  # N x Lq x M x D
    target = [0, 0, 0, 0] if out_rank == 4 else [0, 0, -1]
    b.nodes.append(
        helper.make_node(
            "Reshape", [total, b.const(target, i64)], [out], name=b.name("out")
        )
    )


def _ancestors(graph, names: set[str]) -> list:
    """The nodes needed to compute tensors `names`, in graph order."""
    producer = {o: i for i, node in enumerate(graph.node) for o in node.output}
    keep, todo = set(), list(names)
    while todo:
        t = todo.pop()
        i = producer.get(t)
        if i is None or i in keep:
            continue
        keep.add(i)
        todo.extend(graph.node[i].input)
    return [graph.node[i] for i in sorted(keep)]


def _evaluate(
    model, names: list[str], input_shape: tuple[int, ...]
) -> dict[str, np.ndarray]:
    """Run just the part of the model that computes `names`, on a blank input."""
    import onnx
    import onnxruntime as ort
    from onnx import helper, numpy_helper

    g = model.graph
    found = {i.name: numpy_helper.to_array(i) for i in g.initializer if i.name in names}
    rest = [n for n in names if n not in found]
    if not rest:
        return found
    nodes = _ancestors(g, set(rest))
    if any(n.op_type == PLUGIN for n in nodes):
        raise ValueError(
            "a level's shape depends on another attention layer, which this can't evaluate"
        )
    used = {t for n in nodes for t in n.input}
    sess, error = None, None
    for dtype in (
        onnx.TensorProto.INT64,
        onnx.TensorProto.INT32,
        onnx.TensorProto.FLOAT,
    ):  # shapes' type
        sub = helper.make_graph(
            nodes,
            "shapes",
            [i for i in g.input if i.name in used],
            [helper.make_tensor_value_info(n, dtype, None) for n in rest],
            [i for i in g.initializer if i.name in used],
        )
        m = helper.make_model(
            sub,
            opset_imports=[
                o for o in model.opset_import if o.domain in ("", "ai.onnx")
            ],
        )
        m.ir_version = model.ir_version
        try:
            sess = ort.InferenceSession(
                m.SerializeToString(), _quiet(), providers=["CPUExecutionProvider"]
            )
            break
        except Exception as e:  # a type mismatch on the output: try the next type
            error = e
    if sess is None:
        raise ValueError(f"couldn't compute the attention levels' shapes: {error}")
    feeds = {i.name: np.zeros(input_shape, np.float32) for i in sess.get_inputs()}
    found.update(zip(rest, sess.run(rest, feeds)))
    return found


def _out_rank(graph, out: str, m_times_d: int | None) -> int:
    """TensorRT's plugin returns N x Lq x M x D. A model whose next layer is a MatMul over
    M * D channels was traced from PyTorch's N x Lq x (M * D) instead; match whichever it is."""
    weights = {i.name: tuple(i.dims) for i in graph.initializer}
    for node in graph.node:
        if out in node.input and node.op_type in ("MatMul", "Gemm"):
            other = [weights.get(t) for t in node.input if t != out]
            if other and other[0] and (m_times_d is None or other[0][0] == m_times_d):
                return 3
    return 4


def _rewrite(model, plugins, shapes, rank: int | None):
    """A copy of model with each plugin node replaced. rank None picks it from the next layer."""
    import onnx

    model = onnx.ModelProto.FromString(model.SerializeToString())
    g = model.graph
    value_dims = {
        i.name: i.type.tensor_type.shape.dim for i in [*g.value_info, *g.input]
    }
    opset = max(o.version for o in model.opset_import if o.domain in ("", "ai.onnx"))
    rebuilt, inits, used = [], [], set()
    for node in g.node:
        if node.op_type != PLUGIN:
            rebuilt.append(node)
            continue
        levels = [
            (int(h), int(w))
            for h, w in np.asarray(shapes[node.input[1]]).reshape(-1, 2)
        ]
        dims = value_dims.get(node.input[0])
        md = (
            dims[2].dim_value * dims[3].dim_value
            if dims and len(dims) == 4 and dims[3].dim_value
            else None
        )
        r = rank or _out_rank(g, node.output[0], md)
        used.add(r)
        b = _Builder(node.name or node.output[0], rebuilt, inits)
        args = (node.input[0], node.input[3], node.input[4], levels, node.output[0], r)
        if (
            opset >= 16
        ):  # GridSample's first opset; its bilinear mode was renamed linear in 20
            _attention_grid(b, *args, mode="linear" if opset >= 20 else "bilinear")
        else:
            _attention(b, *args)
    del g.node[:]
    g.node.extend(rebuilt)
    g.initializer.extend(inits)
    # Drop what only the plugin nodes used (their level start indices, for one), so ONNX
    # Runtime doesn't warn about each unused constant.
    needed = _names_used(g) | {o.name for o in g.output} | {i.name for i in g.input}
    keep = [i for i in g.initializer if i.name in needed]
    del g.initializer[:]
    g.initializer.extend(keep)
    kept = [o for o in model.opset_import if o.domain != "nvidia"]
    del model.opset_import[:]
    model.opset_import.extend(kept)
    return model, levels, used


def _names_used(graph) -> set[str]:
    """Every tensor name a node reads, inside If and Loop bodies too."""
    names = set()
    for n in graph.node:
        names.update(n.input)
        for a in n.attribute:
            for sub in [a.g, *a.graphs] if a.HasField("g") or a.graphs else []:
                names |= _names_used(sub)
    return names


def _quiet():
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.log_severity_level = 3  # errors only
    return opts


def _runs(model, input_shape) -> str | None:
    """None if ONNX Runtime loads the model and runs it on a blank input, else the error."""
    import onnxruntime as ort

    try:
        sess = ort.InferenceSession(
            model.SerializeToString(), _quiet(), providers=["CPUExecutionProvider"]
        )
        first, *rest = sess.get_inputs()
        feeds = {first.name: np.zeros(input_shape, np.float32)}
        for i in rest:
            feeds[i.name] = np.zeros(
                [d if isinstance(d, int) else 1 for d in i.shape],
                np.float64 if i.type == "tensor(double)" else np.float32,
            )
        sess.run(None, feeds)
    except Exception as e:  # ONNX Runtime raises its own error types
        return str(e).splitlines()[0]
    return None


def _fix_batch(model, batch: int) -> None:
    """Give each graph input a fixed batch size. The lab sends one frame at a time, and Core ML
    takes far more of a graph whose shapes are all known when the session starts."""
    for i in model.graph.input:
        dims = i.type.tensor_type.shape.dim
        if dims and not dims[0].HasField("dim_value"):
            dims[0].dim_value = batch


def make_portable(
    src: Path, dest: Path | None = None, input_shape=(1, 3, 544, 960), log=print
) -> Path:
    """Rewrite every attention plugin node in `src`, check that the result runs, and save it."""
    import onnx

    model = onnx.load(str(src))
    plugins = [n for n in model.graph.node if n.op_type == PLUGIN]
    if not plugins:
        raise ValueError(
            f"{src.name} has no {PLUGIN} nodes; it should already run in ONNX Runtime"
        )
    if not any(
        o.domain in ("", "ai.onnx") and o.version >= 11 for o in model.opset_import
    ):
        raise ValueError("the rewrite needs ONNX opset 11 or later")
    shapes = _evaluate(model, sorted({p.input[1] for p in plugins}), input_shape)

    errors, tried = [], []
    for rank in (
        None,
        4,
        3,
    ):  # the next layer's guess first, then each output shape in turn
        out, levels, ranks = _rewrite(model, plugins, shapes, rank)
        if ranks in tried:
            continue
        tried.append(ranks)
        error = _runs(out, input_shape)
        if error is None:
            break
        errors.append(error)
    else:
        raise ValueError("the rewritten model doesn't run: " + " | ".join(errors))

    _fix_batch(out, input_shape[0])
    if (error := _runs(out, input_shape)) is not None:
        raise ValueError(
            "the rewritten model doesn't run with a fixed batch size: " + error
        )
    dest = dest or portable_path(src)
    onnx.save(out, str(dest))
    shape = " and ".join(
        sorted({"N x Lq x M x D" if r == 4 else "N x Lq x (M x D)" for r in ranks})
    )
    log(
        f"Rewrote {len(plugins)} attention layers ({len(levels)} levels: "
        + ", ".join(f"{h}x{w}" for h, w in levels)
        + f"; output {shape}) into {dest.name}. It takes one frame at a time and runs on a blank one."
    )
    return dest
