"""Pure-Python TFLite (float16) to ONNX (opset 13, float32) converter
for MediaPipe Face Landmarker models (face_detector + face_landmarks_detector).

Zero TensorFlow dependency. Uses only Python stdlib + numpy + onnxruntime (for verification).
Emits standard ONNX protobuf binary directly (wire format, spec opset 13).
"""

from __future__ import annotations

import pathlib
import struct
import sys
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Minimal Protobuf encoder for ONNX ModelProto (opset 13)
# ---------------------------------------------------------------------------

def _varint(val: int) -> bytes:
    if val < 0:
        val &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _tag(field_no: int, wire_type: int) -> bytes:
    return _varint((field_no << 3) | wire_type)


def _pb_varint(field_no: int, val: int) -> bytes:
    return _tag(field_no, 0) + _varint(val)


def _pb_bytes(field_no: int, data: bytes) -> bytes:
    return _tag(field_no, 2) + _varint(len(data)) + data


def _pb_str(field_no: int, s: str) -> bytes:
    return _pb_bytes(field_no, s.encode("utf-8"))


def _pb_packed_i64(field_no: int, vals: list[int]) -> bytes:
    payload = b"".join(_varint(v) for v in vals)
    return _pb_bytes(field_no, payload)


def _pb_tensor(name: str, arr: np.ndarray) -> bytes:
    arr = np.ascontiguousarray(arr)
    if arr.dtype == np.float32:
        data_type = 1  # FLOAT
    elif arr.dtype == np.int64:
        data_type = 7  # INT64
    elif arr.dtype == np.int32:
        data_type = 6  # INT32
    else:
        raise ValueError(f"Unsupported tensor dtype: {arr.dtype}")
    buf = bytearray()
    for d in arr.shape:
        buf += _pb_varint(1, int(d))  # dims
    buf += _pb_varint(2, data_type)  # data_type
    buf += _pb_str(8, name)  # name
    buf += _pb_bytes(9, arr.tobytes())  # raw_data
    return bytes(buf)


def _pb_value_info(name: str, shape: list[int], data_type: int = 1) -> bytes:
    dims = bytearray()
    for d in shape:
        dim = _pb_varint(1, int(d))  # dim_value
        dims += _pb_bytes(1, dim)  # TensorShapeProto.dim
    tensor_type = _pb_varint(1, data_type) + _pb_bytes(2, bytes(dims))
    type_proto = _pb_bytes(1, tensor_type)
    return _pb_str(1, name) + _pb_bytes(2, type_proto)


def _pb_attr(name: str, val: Any) -> bytes:
    buf = bytearray()
    buf += _pb_str(1, name)
    if isinstance(val, int):
        buf += _pb_varint(3, val)  # i
        buf += _pb_varint(20, 2)  # AttributeType.INT
    elif isinstance(val, float):
        buf += _tag(2, 5) + struct.pack("<f", val)  # f
        buf += _pb_varint(20, 1)  # AttributeType.FLOAT
    elif isinstance(val, str):
        buf += _pb_str(4, val)  # s
        buf += _pb_varint(20, 3)  # AttributeType.STRING
    elif isinstance(val, list) and all(isinstance(x, int) for x in val):
        for x in val:
            buf += _pb_varint(8, x)  # ints (unpacked repeated int64)
        buf += _pb_varint(20, 7)  # AttributeType.INTS
    else:
        raise ValueError(f"Unsupported attr {name}={val!r}")
    return bytes(buf)


def _pb_node(op_type: str, inputs: list[str], outputs: list[str], name: str, attrs: dict[str, Any] | None = None) -> bytes:
    buf = bytearray()
    for inp in inputs:
        buf += _pb_str(1, inp)
    for out in outputs:
        buf += _pb_str(2, out)
    buf += _pb_str(3, name)
    buf += _pb_str(4, op_type)
    if attrs:
        for k, v in attrs.items():
            buf += _pb_bytes(5, _pb_attr(k, v))
    return bytes(buf)


def build_onnx_model(
    graph_name: str,
    nodes: list[bytes],
    initializers: dict[str, np.ndarray],
    inputs: list[tuple[str, list[int]]],
    outputs: list[tuple[str, list[int]]],
) -> bytes:
    graph = bytearray()
    for n in nodes:
        graph += _pb_bytes(1, n)
    graph += _pb_str(2, graph_name)
    for name, arr in initializers.items():
        graph += _pb_bytes(5, _pb_tensor(name, arr))
    for name, shape in inputs:
        graph += _pb_bytes(11, _pb_value_info(name, shape))
    for name, shape in outputs:
        graph += _pb_bytes(12, _pb_value_info(name, shape))

    opset = _pb_str(1, "") + _pb_varint(2, 13)  # ai.onnx v13
    model = bytearray()
    model += _pb_varint(1, 7)  # ir_version = 7
    model += _pb_bytes(8, opset)
    model += _pb_str(2, "lazy-reader-tflite2onnx")
    model += _pb_bytes(7, bytes(graph))
    return bytes(model)


# ---------------------------------------------------------------------------
# Minimal FlatBuffers TFLite reader
# ---------------------------------------------------------------------------

class TFLiteReader:
    def __init__(self, path: pathlib.Path):
        self.buf = path.read_bytes()
        self.root = struct.unpack_from("<I", self.buf, 0)[0]

        oc_f = self._vf(self.root, 1)
        self.opcodes: list[int] = []
        for i in range(self._vlen(oc_f)):
            oc = self._vtbl(oc_f, i)
            dep = self._vf(oc, 0)
            b = self.buf[dep] if dep is not None else 0
            ext = self._vf(oc, 3)
            b_ext = struct.unpack_from("<i", self.buf, ext)[0] if ext is not None else b
            self.opcodes.append(b_ext if b_ext else b)

        self.buffers_f = self._vf(self.root, 4)
        sg = self._vtbl(self._vf(self.root, 2), 0)
        self.tensors_f = self._vf(sg, 0)
        self.inputs = self._ri32(self._vf(sg, 1))
        self.outputs = self._ri32(self._vf(sg, 2))
        self.ops_f = self._vf(sg, 3)

    def _vf(self, t: int, idx: int) -> int | None:
        vt = t - struct.unpack_from("<i", self.buf, t)[0]
        vs = struct.unpack_from("<H", self.buf, vt)[0]
        off = 4 + 2 * idx
        if off >= vs:
            return None
        fo = struct.unpack_from("<H", self.buf, vt + off)[0]
        return t + fo if fo else None

    def _vlen(self, f: int | None) -> int:
        if f is None:
            return 0
        v = f + struct.unpack_from("<I", self.buf, f)[0]
        return struct.unpack_from("<I", self.buf, v)[0]

    def _vtbl(self, f: int, i: int) -> int:
        v = f + struct.unpack_from("<I", self.buf, f)[0]
        e = v + 4 + 4 * i
        return e + struct.unpack_from("<I", self.buf, e)[0]

    def _ri32(self, f: int | None) -> list[int]:
        if f is None:
            return []
        v = f + struct.unpack_from("<I", self.buf, f)[0]
        n = struct.unpack_from("<I", self.buf, v)[0]
        return list(struct.unpack_from(f"<{n}i", self.buf, v + 4))

    def _rstr(self, f: int | None) -> str:
        if f is None:
            return ""
        s = f + struct.unpack_from("<I", self.buf, f)[0]
        n = struct.unpack_from("<I", self.buf, s)[0]
        return self.buf[s + 4 : s + 4 + n].decode("utf-8", "replace")

    def _rbytes(self, f: int | None) -> bytes:
        if f is None:
            return b""
        v = f + struct.unpack_from("<I", self.buf, f)[0]
        n = struct.unpack_from("<I", self.buf, v)[0]
        return self.buf[v + 4 : v + 4 + n]

    def read_tensor(self, tid: int) -> dict[str, Any]:
        t = self._vtbl(self.tensors_f, tid)
        shape = self._ri32(self._vf(t, 0))
        dt_f = self._vf(t, 1)
        dtype_id = self.buf[dt_f] if dt_f is not None else 0
        buf_f = self._vf(t, 2)
        buf_idx = struct.unpack_from("<I", self.buf, buf_f)[0] if buf_f is not None else 0
        name = self._rstr(self._vf(t, 3))
        btbl = self._vtbl(self.buffers_f, buf_idx)
        raw = self._rbytes(self._vf(btbl, 0))
        data = None
        if raw:
            np_dt = {0: np.float32, 1: np.float16, 2: np.int32, 3: np.uint8, 4: np.int64, 9: np.int8}[dtype_id]
            data = np.frombuffer(raw, dtype=np_dt).copy().reshape(shape)
        return {"id": tid, "shape": shape, "dtype": dtype_id, "name": name, "data": data}

    def read_ops(self) -> list[dict[str, Any]]:
        ops = []
        for i in range(self._vlen(self.ops_f)):
            op = self._vtbl(self.ops_f, i)
            oi_f = self._vf(op, 0)
            oi = struct.unpack_from("<I", self.buf, oi_f)[0] if oi_f else 0
            code = self.opcodes[oi]
            ins = self._ri32(self._vf(op, 1))
            outs = self._ri32(self._vf(op, 2))
            opt_t = self._vf(op, 4)
            opt_table = (opt_t + struct.unpack_from("<I", self.buf, opt_t)[0]) if opt_t is not None else None
            ops.append({"idx": i, "code": code, "inputs": ins, "outputs": outs, "opt": opt_table})
        return ops

    def opt_byte(self, opt: int | None, field_idx: int, default: int = 0) -> int:
        if opt is None:
            return default
        f = self._vf(opt, field_idx)
        return self.buf[f] if f is not None else default

    def opt_i32(self, opt: int | None, field_idx: int, default: int = 0) -> int:
        if opt is None:
            return default
        f = self._vf(opt, field_idx)
        return struct.unpack_from("<i", self.buf, f)[0] if f is not None else default


# ---------------------------------------------------------------------------
# Helpers for TFLite SAME padding
# ---------------------------------------------------------------------------

def _same_pads(h_in: int, w_in: int, kh: int, kw: int, sh: int, sw: int) -> list[int]:
    h_out = (h_in + sh - 1) // sh
    w_out = (w_in + sw - 1) // sw
    pad_h = max((h_out - 1) * sh + kh - h_in, 0)
    pad_w = max((w_out - 1) * sw + kw - w_in, 0)
    pt = pad_h // 2
    pb = pad_h - pt
    pl = pad_w // 2
    pr = pad_w - pl
    return [pt, pl, pb, pr]


def _fused_act(nodes: list[bytes], act_code: int, src: str, dst: str, tag: str) -> None:
    if act_code == 0:  # NONE
        return
    if act_code == 1:  # RELU
        nodes.append(_pb_node("Relu", [src], [dst], f"{tag}_relu"))
    else:
        raise ValueError(f"Unsupported fused activation: {act_code}")


# ---------------------------------------------------------------------------
# Conversion (all 4D activations kept in NCHW inside ONNX graph)
# ---------------------------------------------------------------------------

def convert(tflite_path: pathlib.Path, onnx_path: pathlib.Path) -> None:
    r = TFLiteReader(tflite_path)
    tensors = {tid: r.read_tensor(tid) for tid in range(r._vlen(r.tensors_f))}
    ops = r.read_ops()

    # Fold DEQUANTIZE into constant fp32 arrays.
    consts: dict[int, np.ndarray] = {}
    for tid, t in tensors.items():
        if t["data"] is not None:
            consts[tid] = t["data"]

    for op in ops:
        if op["code"] == 6:  # DEQUANTIZE
            src, dst = op["inputs"][0], op["outputs"][0]
            if src not in consts:
                raise ValueError(f"Non-constant DEQUANTIZE src={src}")
            consts[dst] = consts[src].astype(np.float32)

    nodes: list[bytes] = []
    inits: dict[str, np.ndarray] = {}
    # Map tflite tensor id -> (onnx name, is_nchw_4d)
    tmap: dict[int, tuple[str, bool]] = {}

    def get_init_name(name: str, arr: np.ndarray) -> str:
        inits[name] = arr
        return name

    # Inputs: keep exact NHWC shape for callers, transpose to NCHW internally.
    graph_inputs: list[tuple[str, list[int]]] = []
    for tid in r.inputs:
        t = tensors[tid]
        orig_name = t["name"] or f"input_{tid}"
        graph_inputs.append((orig_name, t["shape"]))
        if len(t["shape"]) == 4:
            nchw_name = f"{orig_name}_nchw"
            nodes.append(_pb_node("Transpose", [orig_name], [nchw_name], f"in_trans_{tid}", {"perm": [0, 3, 1, 2]}))
            tmap[tid] = (nchw_name, True)
        else:
            tmap[tid] = (orig_name, False)

    def ensure_nchw(tid: int) -> str:
        name, is_nchw = tmap[tid]
        if is_nchw:
            return name
        raise ValueError(f"Expected 4D NCHW tensor for tid={tid} ({name})")

    def ensure_nhwc(tid: int, tag: str) -> str:
        name, is_nchw = tmap[tid]
        if not is_nchw:
            return name
        out = f"{name}_nhwc_{tag}"
        nodes.append(_pb_node("Transpose", [name], [out], f"to_nhwc_{tag}", {"perm": [0, 2, 3, 1]}))
        return out

    # Track output shape expectations for sanity
    for op in ops:
        code = op["code"]
        idx = op["idx"]
        ins = op["inputs"]
        outs = op["outputs"]
        opt = op["opt"]

        if code == 6:  # DEQUANTIZE (already folded)
            continue

        elif code == 3:  # CONV_2D
            # Conv2DOptions: padding(0), stride_w(1), stride_h(2), fused_activation(3), dilation_w(4), dilation_h(5)
            padding = r.opt_byte(opt, 0)
            sw = r.opt_i32(opt, 1, 1)
            sh = r.opt_i32(opt, 2, 1)
            act = r.opt_byte(opt, 3)
            dw = r.opt_i32(opt, 4, 1)
            dh = r.opt_i32(opt, 5, 1)

            x = ensure_nchw(ins[0])
            in_shape = tensors[ins[0]]["shape"]  # NHWC
            w_ohwi = consts[ins[1]].astype(np.float32)  # [O, KH, KW, I]
            w_oihw = np.transpose(w_ohwi, (0, 3, 1, 2))
            w_name = get_init_name(f"w_conv_{idx}", w_oihw)
            conv_inputs = [x, w_name]
            if len(ins) > 2 and ins[2] >= 0:
                b_name = get_init_name(f"b_conv_{idx}", consts[ins[2]].astype(np.float32))
                conv_inputs.append(b_name)

            kh, kw = w_oihw.shape[2], w_oihw.shape[3]
            if padding == 0:  # SAME
                pads = _same_pads(in_shape[1], in_shape[2], kh, kw, sh, sw)
            else:  # VALID
                pads = [0, 0, 0, 0]

            out_name = f"t_{outs[0]}"
            conv_out = f"{out_name}_pre" if act != 0 else out_name
            nodes.append(
                _pb_node(
                    "Conv",
                    conv_inputs,
                    [conv_out],
                    f"conv_{idx}",
                    {
                        "strides": [sh, sw],
                        "pads": pads,
                        "dilations": [dh, dw],
                        "group": 1,
                    },
                )
            )
            _fused_act(nodes, act, conv_out, out_name, f"conv_{idx}")
            tmap[outs[0]] = (out_name, True)

        elif code == 4:  # DEPTHWISE_CONV_2D
            # DepthwiseConv2DOptions: padding(0), stride_w(1), stride_h(2), depth_multiplier(3), fused_act(4), dil_w(5), dil_h(6)
            padding = r.opt_byte(opt, 0)
            sw = r.opt_i32(opt, 1, 1)
            sh = r.opt_i32(opt, 2, 1)
            dm = r.opt_i32(opt, 3, 1)
            act = r.opt_byte(opt, 4)
            dw = r.opt_i32(opt, 5, 1)
            dh = r.opt_i32(opt, 6, 1)

            x = ensure_nchw(ins[0])
            in_shape = tensors[ins[0]]["shape"]  # NHWC
            c_in = in_shape[3]
            # TFLite depthwise weight shape: [1, KH, KW, C_in * dm]
            w_raw = consts[ins[1]].astype(np.float32)
            kh, kw, c_out = w_raw.shape[1], w_raw.shape[2], w_raw.shape[3]
            # Reshape to [KH, KW, C_in, dm] -> transpose to [C_in*dm, 1, KH, KW]
            if dm != 1:
                w_oihw = np.transpose(w_raw.reshape(kh, kw, c_in, dm), (2, 3, 0, 1)).reshape(c_out, 1, kh, kw)
            else:
                w_oihw = np.transpose(w_raw[0], (2, 0, 1)).reshape(c_out, 1, kh, kw)

            w_name = get_init_name(f"w_dw_{idx}", w_oihw)
            conv_inputs = [x, w_name]
            if len(ins) > 2 and ins[2] >= 0:
                b_name = get_init_name(f"b_dw_{idx}", consts[ins[2]].astype(np.float32))
                conv_inputs.append(b_name)

            if padding == 0:
                pads = _same_pads(in_shape[1], in_shape[2], kh, kw, sh, sw)
            else:
                pads = [0, 0, 0, 0]

            out_name = f"t_{outs[0]}"
            conv_out = f"{out_name}_pre" if act != 0 else out_name
            nodes.append(
                _pb_node(
                    "Conv",
                    conv_inputs,
                    [conv_out],
                    f"dwconv_{idx}",
                    {
                        "strides": [sh, sw],
                        "pads": pads,
                        "dilations": [dh, dw],
                        "group": c_in,
                    },
                )
            )
            _fused_act(nodes, act, conv_out, out_name, f"dwconv_{idx}")
            tmap[outs[0]] = (out_name, True)

        elif code == 0:  # ADD
            act = r.opt_byte(opt, 0)
            a, b = tmap[ins[0]], tmap[ins[1]]
            if a[1] != b[1]:
                raise ValueError(f"ADD layout mismatch: {a} vs {b}")
            out_name = f"t_{outs[0]}"
            add_out = f"{out_name}_pre" if act != 0 else out_name
            nodes.append(_pb_node("Add", [a[0], b[0]], [add_out], f"add_{idx}"))
            _fused_act(nodes, act, add_out, out_name, f"add_{idx}")
            tmap[outs[0]] = (out_name, a[1])

        elif code == 17:  # MAX_POOL_2D
            # Pool2DOptions: padding(0), stride_w(1), stride_h(2), filter_width(3), filter_height(4), fused_act(5)
            padding = r.opt_byte(opt, 0)
            sw = r.opt_i32(opt, 1, 1)
            sh = r.opt_i32(opt, 2, 1)
            kw = r.opt_i32(opt, 3, 2)
            kh = r.opt_i32(opt, 4, 2)
            act = r.opt_byte(opt, 5)

            x = ensure_nchw(ins[0])
            in_shape = tensors[ins[0]]["shape"]
            pads = _same_pads(in_shape[1], in_shape[2], kh, kw, sh, sw) if padding == 0 else [0, 0, 0, 0]
            out_name = f"t_{outs[0]}"
            pool_out = f"{out_name}_pre" if act != 0 else out_name
            nodes.append(
                _pb_node(
                    "MaxPool",
                    [x],
                    [pool_out],
                    f"maxpool_{idx}",
                    {"kernel_shape": [kh, kw], "strides": [sh, sw], "pads": pads},
                )
            )
            _fused_act(nodes, act, pool_out, out_name, f"maxpool_{idx}")
            tmap[outs[0]] = (out_name, True)

        elif code == 19:  # RELU
            x_name, is_nchw = tmap[ins[0]]
            out_name = f"t_{outs[0]}"
            nodes.append(_pb_node("Relu", [x_name], [out_name], f"relu_{idx}"))
            tmap[outs[0]] = (out_name, is_nchw)

        elif code == 14:  # LOGISTIC (sigmoid)
            x_name, is_nchw = tmap[ins[0]]
            out_name = f"t_{outs[0]}"
            nodes.append(_pb_node("Sigmoid", [x_name], [out_name], f"sigmoid_{idx}"))
            tmap[outs[0]] = (out_name, is_nchw)

        elif code == 54:  # PRELU
            x = ensure_nchw(ins[0])
            alpha = consts[ins[1]].astype(np.float32)
            # In TFLite alpha is [1, 1, C] (broadcast over NHWC). For NCHW, reshape to [1, C, 1, 1] or [C, 1, 1].
            c = alpha.shape[-1]
            alpha_nchw = alpha.reshape(1, c, 1, 1)
            a_name = get_init_name(f"alpha_prelu_{idx}", alpha_nchw)
            out_name = f"t_{outs[0]}"
            nodes.append(_pb_node("PRelu", [x, a_name], [out_name], f"prelu_{idx}"))
            tmap[outs[0]] = (out_name, True)

        elif code == 34:  # PAD
            x_name, is_nchw = tmap[ins[0]]
            p_nhwc = consts[ins[1]].astype(np.int64)  # [4, 2]
            if is_nchw:
                # Reorder axes from [N, H, W, C] -> [N, C, H, W]
                p = p_nhwc[[0, 3, 1, 2], :]
            else:
                p = p_nhwc
            # ONNX Pad expects [x1_begin, x2_begin, ..., x1_end, x2_end, ...]
            pads_onnx = np.concatenate([p[:, 0], p[:, 1]]).astype(np.int64)
            p_name = get_init_name(f"pads_{idx}", pads_onnx)
            out_name = f"t_{outs[0]}"
            nodes.append(_pb_node("Pad", [x_name, p_name], [out_name], f"pad_{idx}", {"mode": "constant"}))
            tmap[outs[0]] = (out_name, is_nchw)

        elif code == 22:  # RESHAPE
            in_t = tensors[ins[0]]
            out_t = tensors[outs[0]]
            out_shape = np.array(out_t["shape"], dtype=np.int64)
            # Reshaping 4D NHWC tensor must happen in NHWC order!
            x_nhwc = ensure_nhwc(ins[0], f"reshape_{idx}")
            s_name = get_init_name(f"shape_{idx}", out_shape)
            out_name = f"t_{outs[0]}"
            nodes.append(_pb_node("Reshape", [x_nhwc, s_name], [out_name], f"reshape_{idx}"))
            # Output of reshape is in logical TFLite order (not NCHW).
            tmap[outs[0]] = (out_name, False)

        elif code == 2:  # CONCATENATION
            # ConcatenationOptions: axis(0), fused_act(1)
            axis = r.opt_i32(opt, 0, 0)
            act = r.opt_byte(opt, 1)
            rank = len(tensors[ins[0]]["shape"])
            if axis < 0:
                axis += rank
            all_nchw = all(tmap[t][1] for t in ins)
            if all_nchw and rank == 4:
                in_names = [tmap[t][0] for t in ins]
                # NHWC axis -> NCHW axis
                axis_nchw = [0, 2, 3, 1][axis]
                out_is_nchw = True
                use_axis = axis_nchw
            else:
                in_names = [ensure_nhwc(t, f"cat_{idx}_{k}") for k, t in enumerate(ins)]
                out_is_nchw = False
                use_axis = axis
            out_name = f"t_{outs[0]}"
            cat_out = f"{out_name}_pre" if act != 0 else out_name
            nodes.append(_pb_node("Concat", in_names, [cat_out], f"concat_{idx}", {"axis": use_axis}))
            _fused_act(nodes, act, cat_out, out_name, f"concat_{idx}")
            tmap[outs[0]] = (out_name, out_is_nchw)

        else:
            raise ValueError(f"Unsupported TFLite opcode {code} at op {idx}")

    # Outputs: convert back to NHWC if still in NCHW so outputs match TFLite exactly.
    graph_outputs: list[tuple[str, list[int]]] = []
    for tid in r.outputs:
        t = tensors[tid]
        out_name = t["name"] or f"output_{tid}"
        src_name, is_nchw = tmap[tid]
        if is_nchw:
            nodes.append(_pb_node("Transpose", [src_name], [out_name], f"out_trans_{tid}", {"perm": [0, 2, 3, 1]}))
        else:
            nodes.append(_pb_node("Identity", [src_name], [out_name], f"out_id_{tid}"))
        graph_outputs.append((out_name, t["shape"]))

    onnx_bytes = build_onnx_model(tflite_path.stem, nodes, inits, graph_inputs, graph_outputs)
    onnx_path.write_bytes(onnx_bytes)
    print(f"Wrote {onnx_path} ({len(onnx_bytes):,} bytes, {len(nodes)} nodes, {len(inits)} initializers)")


if __name__ == "__main__":
    models = pathlib.Path(r"d:\LazyReader\assets\models")
    convert(models / "extracted" / "face_detector.tflite", models / "face_detector.onnx")
    convert(models / "extracted" / "face_landmarks_detector.tflite", models / "face_landmarks.onnx")
