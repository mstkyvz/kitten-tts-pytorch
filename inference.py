#!/usr/bin/env python
"""Text-to-speech inference with the PyTorch KittenTTS model.

Usage:
    python inference.py --text "Hello from PyTorch." --voice expr-voice-2-f --out out.wav
"""
import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--voice", default="expr-voice-5-m")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--out", default="output.wav")
    ap.add_argument("--weights", default="WEIGHTS")
    args = ap.parse_args()

    from kitten_tts_pytorch import KittenTTS

    tts = KittenTTS.from_files(
        checkpoint_path=f"{args.weights}/kitten_tts_nano_v0_8.pth",
        voices_path=f"{args.weights}/voices.npz",
        config_path=f"{args.weights}/config.json",
    )
    tts.generate_to_file(args.text, args.out, voice=args.voice, speed=args.speed)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
