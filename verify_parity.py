#!/usr/bin/env python
"""Verify numerical parity between the original KittenTTS ONNX model and this
PyTorch reimplementation.

Methodology
-----------
The graph has exactly two stochastic ops (random initial harmonic phase and
additive noise inside SineGen) and one numerically chaotic op (sin of an
accumulated phase that reaches ~1e5 radians, where float32 itself carries
~1e-2 rad of quantization error — bit-identical results across two runtimes
are impossible there by construction). Therefore this script checks:

1. `duration` output           -> must match ONNX exactly (integer)
2. deterministic intermediates -> en / asr / F0 / N taps, float-level match
3. full network with the harmonic source injected from ONNX
                               -> waveform correlation ~1.0 (proves every
                                  layer incl. iSTFT is faithful)
4. free-running waveform       -> high correlation + small log-spectral
                                  distance (differences = float32 phase noise)

Usage:
    python verify_parity.py --onnx kitten_tts_nano_v0_8.onnx --voices voices.npz
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as Fn

TAPS = {
    "en": "/MatMul_output_0",
    "asr": "/MatMul_1_output_0",
    "F0": "/F0_proj/Conv_output_0",
    "N": "/N_proj/Conv_output_0",
    "har": "/decoder/generator/Concat_1_output_0",
}


def make_debug_onnx(onnx_path: str, out_path: str):
    """Zero the two random ops and expose intermediate tensors as outputs."""
    import onnx
    from onnx import helper, TensorProto

    model = onnx.load(onnx_path)
    graph = model.graph
    zero = helper.make_tensor("parity_zero", TensorProto.FLOAT, [], [0.0])
    graph.initializer.append(zero)
    for node in graph.node:
        if node.op_type in ("RandomNormalLike", "RandomUniformLike"):
            node.op_type = "Mul"  # y = x * 0
            node.input.append("parity_zero")
            del node.attribute[:]
    for tensor in TAPS.values():
        graph.output.append(helper.make_tensor_value_info(tensor, TensorProto.FLOAT, None))
    onnx.save(model, out_path)
    return out_path


def rel_err(a, b):
    a, b = np.asarray(a).squeeze(), np.asarray(b).squeeze()
    n = min(a.shape[-1], b.shape[-1])
    a, b = a[..., :n], b[..., :n]
    return np.abs(a - b).max() / max(np.abs(a).max(), 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--voices", required=True)
    ap.add_argument("--text", default="The quick brown fox jumps over the lazy dog.")
    ap.add_argument("--voice", default="expr-voice-2-f")
    ap.add_argument("--speed", type=float, default=1.0)
    args = ap.parse_args()

    import onnxruntime as ort
    from kitten_tts_pytorch.convert import load_kitten_model
    from kitten_tts_pytorch.text import TextFrontend

    tokens = TextFrontend()(args.text)
    voices = np.load(args.voices)
    ref_id = min(len(args.text), voices[args.voice].shape[0] - 1)
    ref_s = voices[args.voice][ref_id:ref_id + 1].astype(np.float32)
    input_ids = np.array([tokens], dtype=np.int64)

    dbg = make_debug_onnx(args.onnx, "/tmp/kitten_parity_dbg.onnx")
    sess = ort.InferenceSession(dbg, providers=["CPUExecutionProvider"])
    outs = sess.run(None, {
        "input_ids": input_ids, "style": ref_s,
        "speed": np.array([args.speed], dtype=np.float32),
    })
    od = dict(zip([o.name for o in sess.get_outputs()], outs))
    onnx_wav, onnx_dur = od["waveform"].squeeze(), od["duration"]

    model = load_kitten_model(args.onnx)
    model.set_deterministic_noise(True)
    ii, rs = torch.from_numpy(input_ids), torch.from_numpy(ref_s)

    # ---- replicate forward, keeping intermediates ---------------------------
    with torch.no_grad():
        input_lengths = torch.full((1,), ii.shape[-1], dtype=torch.long)
        text_mask = torch.arange(input_lengths.max()).unsqueeze(0).expand(1, -1).type_as(input_lengths)
        text_mask = torch.gt(text_mask + 1, input_lengths.unsqueeze(1))
        bert_dur = model.bert(ii, attention_mask=(~text_mask).int())
        d_en = model.bert_encoder(bert_dur).transpose(-1, -2)
        s = rs[:, 128:]
        d = model.predictor.text_encoder(d_en, s, input_lengths, text_mask)
        x, _ = model.predictor.lstm(d)
        duration = torch.sigmoid(model.predictor.duration_proj(x)).sum(axis=-1) / args.speed
        pred_dur = torch.round(duration).clamp(min=1).long().squeeze(0)
        aln = model.build_alignment(pred_dur, ii.shape[1])
        en = d.transpose(-1, -2) @ aln
        F0_pred, N_pred = model.predictor.F0Ntrain(en, s)
        t_en = model.text_encoder(ii, input_lengths, text_mask)
        asr = t_en @ aln
        pt_wav = model.decoder(asr, F0_pred, N_pred, rs[:, :128]).squeeze().numpy()

    # 1) durations
    dur_ok = np.array_equal(onnx_dur, pred_dur.numpy())
    print(f"[1] durations: onnx_total={onnx_dur.sum()} torch_total={pred_dur.sum().item()} exact_match={dur_ok}")

    # 2) intermediates
    errs = {
        "en": rel_err(od[TAPS["en"]], en.numpy()),
        "asr": rel_err(od[TAPS["asr"]], asr.numpy()),
        "F0": rel_err(od[TAPS["F0"]], F0_pred.numpy()),
        "N": rel_err(od[TAPS["N"]], N_pred.numpy()),
    }
    print("[2] intermediates max relative error:", {k: f"{v:.2e}" for k, v in errs.items()})

    # 3) full network with ONNX harmonic source injected
    gen, dec = model.decoder.generator, model.decoder
    s_dec = rs[:, :128]
    har = torch.from_numpy(od[TAPS["har"]])
    with torch.no_grad():
        F0 = dec.F0_conv(F0_pred.unsqueeze(1))
        N = dec.N_conv(N_pred.unsqueeze(1))
        xg = torch.cat([asr, F0, N], axis=1)
        xg = dec.encode(xg, s_dec)
        asr_res = dec.asr_res(asr)
        res = True
        for block in dec.decode:
            if res:
                xg = torch.cat([xg, asr_res, F0, N], axis=1)
            xg = block(xg, s_dec)
            if block.upsample_type != "none":
                res = False
        for i in range(gen.num_upsamples):
            xg = Fn.leaky_relu(xg, negative_slope=0.1)
            x_source = gen.noise_res[i](gen.noise_convs[i](har), s_dec)
            xg = gen.ups[i](xg)
            if i == gen.num_upsamples - 1:
                xg = gen.reflection_pad(xg)
            xg = xg + x_source
            xs = None
            for j in range(gen.num_kernels):
                r = gen.resblocks[i * gen.num_kernels + j](xg, s_dec)
                xs = r if xs is None else xs + r
            xg = xs / gen.num_kernels
        xg = Fn.leaky_relu(xg)
        xg = gen.conv_post(xg)
        spec = torch.exp(xg[:, :gen.post_n_fft // 2 + 1, :])
        phase = torch.sin(xg[:, gen.post_n_fft // 2 + 1:, :])
        wav_inj = gen.stft.inverse(spec, phase).squeeze().numpy()
    n = min(len(onnx_wav), len(wav_inj))
    corr_inj = np.corrcoef(onnx_wav[:n], wav_inj[:n])[0, 1]
    max_inj = np.abs(onnx_wav[:n] - wav_inj[:n]).max()
    print(f"[3] source-injected waveform: corr={corr_inj:.8f} max_abs_diff={max_inj:.2e}")

    # 4) free-running waveform (float32 phase accumulation differs by runtime)
    n = min(len(onnx_wav), len(pt_wav))
    corr = np.corrcoef(onnx_wav[:n], pt_wav[:n])[0, 1]
    w = torch.hann_window(1024)
    la = torch.log(torch.stft(torch.from_numpy(onnx_wav[:n]), 1024, 256, window=w, return_complex=True).abs() + 1e-5)
    lb = torch.log(torch.stft(torch.from_numpy(pt_wav[:n].copy()), 1024, 256, window=w, return_complex=True).abs() + 1e-5)
    lsd = (la - lb).abs().mean().item()
    print(f"[4] free-running waveform: corr={corr:.4f} log-spectral-distance={lsd:.4f}")

    assert dur_ok, "duration mismatch"
    assert all(v < 1e-3 for v in errs.values()), f"intermediate mismatch: {errs}"
    assert corr_inj > 0.99999 and max_inj < 1e-3, "network not faithful"
    assert corr > 0.95 and lsd < 0.3, "free-running output diverged more than float noise"
    print("PARITY OK — network is a faithful reimplementation of the ONNX graph.")


if __name__ == "__main__":
    main()
