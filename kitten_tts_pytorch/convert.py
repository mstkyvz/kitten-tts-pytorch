# ONNX -> PyTorch weight converter for KittenTTS.
#
# The ONNX export preserved most parameter names with a `kmodel.` prefix
# (e.g. `kmodel.decoder.encode.conv1.weight`). Three groups need graph-driven
# recovery instead:
#   * LSTM weights   -> anonymous `onnx::LSTM_*` tensors (ONNX gate order iofc,
#                       PyTorch expects ifgo, so rows are reordered)
#   * Linear weights -> anonymous `onnx::MatMul_*` tensors (stored transposed)
#   * weight-normed convs whose folded weights were renamed to node-output paths
# For those we walk the graph nodes: every node name encodes the module path
# (`/decoder/generator/resblocks.1/convs1.0/Conv`), which maps 1:1 onto the
# PyTorch state-dict key. InstanceNorm scale/bias are assigned per node because
# the exporter deduplicated identical tensors across modules.
import re

import numpy as np
import torch


def _node_path_to_key(name: str) -> str:
    """'/decoder/generator/resblocks.1/convs1.0/Conv' -> 'decoder.generator.resblocks.1.convs1.0'"""
    parts = [p for p in name.strip("/").split("/") if p][:-1]  # drop op segment
    # ALBERT layers are shared; unrolled iterations get numeric suffixes
    # (attention_3, ffn_output_7, ...) that must be stripped.
    if parts and parts[0] == "bert":
        parts = [re.sub(r"_\d+$", "", p) for p in parts]
    key = ".".join(parts)
    # The exporter flattened the `kmodel.` root, so submodules of `predictor`
    # lost their prefix. Restore it. DurationEncoder is `predictor.text_encoder`
    # (recognizable by its `lstms.N` children); the token-level TextEncoder kept
    # plain `text_encoder.{embedding,cnn,lstm}` paths.
    if key.startswith("text_encoder_1"):
        key = "text_encoder" + key[len("text_encoder_1"):]
    if key.startswith("text_encoder.lstms"):
        key = "predictor." + key
    elif key.split(".")[0] in {"F0", "N", "F0_proj", "N_proj", "lstm", "shared", "duration_proj"}:
        key = "predictor." + key
    return key


# ONNX LSTM gate order is [input, output, forget, cell]; PyTorch uses
# [input, forget, cell(g), output].
_ONNX2TORCH_GATES = [0, 2, 3, 1]


def _reorder_gates(mat: np.ndarray) -> np.ndarray:
    chunks = np.split(mat, 4, axis=0)
    return np.concatenate([chunks[i] for i in _ONNX2TORCH_GATES], axis=0)


def convert_onnx_to_state_dict(onnx_path: str, verbose: bool = False) -> dict:
    import onnx
    from onnx import numpy_helper

    model = onnx.load(onnx_path)
    graph = model.graph
    inits = {i.name: numpy_helper.to_array(i) for i in graph.initializer}

    state = {}

    def put(key, array, transpose=False):
        arr = np.array(array)
        if transpose:
            arr = arr.T
        arr = np.ascontiguousarray(arr)
        if key in state and not np.array_equal(state[key], arr):
            raise ValueError(f"Conflicting values for {key}")
        state[key] = arr

    # ---- Pass 1: initializers that kept their PyTorch names -----------------
    for name, arr in inits.items():
        if name.startswith("kmodel."):
            put(name[len("kmodel."):], arr)

    # ---- Pass 2: graph-driven recovery --------------------------------------
    for node in graph.node:
        key = _node_path_to_key(node.name)
        weighted = [x for x in node.input if x in inits]

        if node.op_type == "LSTM":
            W, R, B = (inits[node.input[i]] for i in (1, 2, 3))
            for d, suffix in enumerate(["", "_reverse"]):
                put(f"{key}.weight_ih_l0{suffix}", _reorder_gates(W[d]))
                put(f"{key}.weight_hh_l0{suffix}", _reorder_gates(R[d]))
                hidden4 = W.shape[1]
                put(f"{key}.bias_ih_l0{suffix}", _reorder_gates(B[d][:hidden4]))
                put(f"{key}.bias_hh_l0{suffix}", _reorder_gates(B[d][hidden4:]))

        elif node.op_type == "MatMul" and weighted:
            w = inits[weighted[0]]
            if weighted[0].startswith("kmodel."):
                continue  # already handled by name
            if key.startswith("bert.") and not key.endswith((".query", ".key", ".value", ".dense",
                                                             ".ffn", ".ffn_output",
                                                             ".embedding_hidden_mapping_in")):
                continue  # attention-score matmuls etc. have no parameters
            put(f"{key}.weight", w, transpose=True)

        elif node.op_type == "Gemm" and weighted:
            trans_b = next((a.i for a in node.attribute if a.name == "transB"), 0)
            w = inits[weighted[0]]
            if not weighted[0].startswith("kmodel."):
                put(f"{key}.weight", w, transpose=not trans_b)
            if len(weighted) > 1 and not weighted[1].startswith("kmodel."):
                put(f"{key}.bias", inits[weighted[1]])

        elif node.op_type in ("Conv", "ConvTranspose") and weighted:
            names = [x for x in node.input[1:] if x in inits]
            if not names:
                continue
            if key.startswith("decoder.generator.stft") or ".stft" in key:
                continue  # DFT basis constants, rebuilt analytically
            w = inits[names[0]]
            if not names[0].startswith("kmodel."):
                put(f"{key}.weight", w)
            if len(names) > 1 and not names[1].startswith("kmodel."):
                put(f"{key}.bias", inits[names[1]])

        elif node.op_type == "InstanceNormalization":
            scale, bias = inits[node.input[1]], inits[node.input[2]]
            put(f"{key}.weight", scale)
            put(f"{key}.bias", bias)

    # bert_encoder Linear (weight is an anonymous MatMul input; bias kept its name)
    if "bert_encoder.weight" not in state:
        for node in graph.node:
            if node.name.startswith("/bert_encoder") and node.op_type == "MatMul":
                w = inits[[x for x in node.input if x in inits][0]]
                put("bert_encoder.weight", w, transpose=True)

    # Drop tensors that are constants of the export rather than parameters
    state = {k: v for k, v in state.items() if not re.search(r"(Constant|output_0)", k)}

    if verbose:
        for k in sorted(state):
            print(k, list(state[k].shape))

    return {k: torch.from_numpy(np.array(v)) for k, v in state.items()}


def load_kitten_model(onnx_path: str, config: dict = None):
    """Build a KittenModel and load ONNX weights into it. Raises if any real
    model parameter is left uninitialized."""
    from .model import KittenModel

    model = KittenModel(config)
    state = convert_onnx_to_state_dict(onnx_path)
    missing, unexpected = model.load_state_dict(state, strict=False)
    allowed_missing = {
        k for k in missing
        if k.endswith("position_ids") or ".stft." in k or "f0_upsamp" in k
    }
    real_missing = sorted(set(missing) - allowed_missing)
    if real_missing:
        raise RuntimeError(f"Unmapped model parameters: {real_missing}")
    if unexpected:
        raise RuntimeError(f"Converted tensors with no home: {sorted(unexpected)}")
    model.eval()
    return model
