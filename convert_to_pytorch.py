#!/usr/bin/env python
"""Download the KittenTTS ONNX release from Hugging Face and convert it to a
PyTorch checkpoint.

Usage:
    python convert_to_pytorch.py                       # downloads from HF
    python convert_to_pytorch.py --onnx model.onnx     # local ONNX file
Produces:
    WEIGHTS/kitten_tts_nano_v0_8.pth
    WEIGHTS/voices.npz
    WEIGHTS/config.json
"""
import argparse
import json
import os
import shutil

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="KittenML/kitten-tts-nano-0.8")
    ap.add_argument("--onnx", default=None, help="local ONNX path (skips download)")
    ap.add_argument("--voices", default=None, help="local voices.npz path")
    ap.add_argument("--out", default="WEIGHTS")
    args = ap.parse_args()

    onnx_path, voices_path = args.onnx, args.voices
    if onnx_path is None or voices_path is None:
        from huggingface_hub import hf_hub_download
        config_path = hf_hub_download(args.repo, "config.json")
        with open(config_path) as f:
            hf_config = json.load(f)
        if onnx_path is None:
            onnx_path = hf_hub_download(args.repo, hf_config["model_file"])
        if voices_path is None:
            voices_path = hf_hub_download(args.repo, hf_config["voices"])
    else:
        hf_config = {}

    from kitten_tts_pytorch.convert import load_kitten_model
    from kitten_tts_pytorch.model import NANO_CONFIG

    print(f"Converting {onnx_path} ...")
    model = load_kitten_model(onnx_path)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded KittenModel with {n_params / 1e6:.2f}M parameters")

    os.makedirs(args.out, exist_ok=True)
    ckpt_path = os.path.join(args.out, "kitten_tts_nano_v0_8.pth")
    torch.save(model.state_dict(), ckpt_path)
    shutil.copy(voices_path, os.path.join(args.out, "voices.npz"))
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump({**NANO_CONFIG,
                   "speed_priors": hf_config.get("speed_priors", {}),
                   "voice_aliases": hf_config.get("voice_aliases", {})}, f, indent=2)
    print(f"Saved:\n  {ckpt_path}\n  {args.out}/voices.npz\n  {args.out}/config.json")


if __name__ == "__main__":
    main()
