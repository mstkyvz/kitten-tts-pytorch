#!/usr/bin/env python
"""Finetune the PyTorch KittenTTS model on your own recordings (voice cloning /
domain adaptation) — a working end-to-end loop, not just a scaffold.

Recipe
------
* Alignment-free: the model's own duration predictor produces token durations,
  which are rescaled so the synthesized length matches each ground-truth clip
  (300 samples per frame). No forced aligner / MFA required.
* Losses: multi-resolution STFT + log-mel L1 against the ground-truth audio.
* Style: a learnable 256-d style vector (initialized from a base voice in
  voices.npz) is optimized together with the network — this is what captures
  the new speaker's timbre. It is saved into the output voices file.
* Trainable modules (default): decoder + prosody predictor's F0/N branches +
  text_encoder + style vector. ALBERT and the duration path stay frozen so the
  phoneme representation and pacing don't drift on small datasets.

Data: --manifest metadata.csv  (LJSpeech style `wav|text`) or .jsonl with
{"audio": ..., "text": ...} rows.

Example:
    python finetune.py --manifest data/metadata.csv --weights WEIGHTS \
        --base-voice expr-voice-2-f --steps 2000 --out ckpt_myvoice
"""
import argparse
import os
import random

import numpy as np
import torch

from kitten_tts_pytorch import KittenModel
from training.dataset import TTSDataset
from training.losses import MultiResolutionSTFTLoss, MelLoss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--weights", default="WEIGHTS")
    ap.add_argument("--base-voice", default="expr-voice-2-f",
                    help="voice from voices.npz used to initialize the learnable style")
    ap.add_argument("--out", default="ckpt_finetune")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--style-lr", type=float, default=1e-3)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--train-duration", action="store_true",
                    help="also finetune the duration predictor via a total-length "
                         "calibration loss (speaking-rate adaptation; needs more data)")
    ap.add_argument("--scope", choices=["full", "conditioning", "style"], default="full",
                    help="full: decoder+F0/N+text encoder (most capacity, can degrade the "
                         "GAN-trained vocoder without an adversarial loss — use a low lr); "
                         "conditioning: only AdaIN/style-conditioning params + F0/N branches "
                         "(vocoder convs frozen, cannot collapse); style: only the style vector")
    ap.add_argument("--freeze-model", action="store_true",
                    help="alias for --scope style")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device)

    if args.freeze_model:
        args.scope = "style"

    # --- model ----------------------------------------------------------------
    model = KittenModel.from_pretrained(f"{args.weights}/kitten_tts_nano_v0_8.pth").to(device)
    model.train()
    for p in model.bert.parameters():
        p.requires_grad = False
    if not args.train_duration:
        for m in (model.predictor.text_encoder, model.predictor.lstm, model.predictor.duration_proj):
            for p in m.parameters():
                p.requires_grad = False
        model.bert_encoder.requires_grad_(False)
    if args.scope == "style":
        for p in model.parameters():
            p.requires_grad = False
    elif args.scope == "conditioning":
        # Freeze everything, then re-enable only style-conditioning parameters
        # and the prosody (F0/energy) branches. The vocoder's conv stack stays
        # frozen, so audio quality cannot collapse; timbre shifts via AdaIN.
        for p in model.parameters():
            p.requires_grad = False
        for m in (model.predictor.F0, model.predictor.N,
                  model.predictor.F0_proj, model.predictor.N_proj, model.predictor.shared):
            for p in m.parameters():
                p.requires_grad = True
        for name, p in model.decoder.named_parameters():
            if ".fc." in name or ".norm." in name or "norm1." in name or "norm2." in name:
                p.requires_grad = True

    # --- learnable style --------------------------------------------------------
    voices = np.load(f"{args.weights}/voices.npz")
    base = voices[args.base_voice].mean(axis=0) if voices[args.base_voice].ndim > 1 \
        else voices[args.base_voice]
    style = torch.nn.Parameter(torch.from_numpy(base.astype(np.float32)).clone().to(device))

    net_params = [p for p in model.parameters() if p.requires_grad]
    param_groups = [{"params": [style], "lr": args.style_lr}]
    if net_params:
        param_groups.append({"params": net_params, "lr": args.lr})
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)

    stft_loss = MultiResolutionSTFTLoss().to(device)
    mel_loss = MelLoss(sample_rate=model.sample_rate).to(device)

    ds = TTSDataset(args.manifest, sample_rate=model.sample_rate)
    print(f"[finetune] {len(ds)} clips | trainable net params: "
          f"{sum(p.numel() for p in net_params) / 1e6:.2f}M | device={device}")

    order = list(range(len(ds)))
    random.shuffle(order)
    it, ema = 0, None
    opt.zero_grad()
    for step in range(1, args.steps + 1):
        if it >= len(order):
            random.shuffle(order)
            it = 0
        sample = ds[order[it]]
        it += 1

        tokens = sample["tokens"].unsqueeze(0).to(device)
        wav_gt = sample["wav"].to(device)
        target_frames = max(int(round(wav_gt.shape[-1] / model.samples_per_frame)), tokens.shape[1])
        wav_gt = wav_gt[: target_frames * model.samples_per_frame]

        ref_s = style.unsqueeze(0)
        audio, duration, pred_dur = model.train_forward(tokens, ref_s, target_frames=target_frames)

        loss = stft_loss(audio, wav_gt) + mel_loss(audio, wav_gt)
        if args.train_duration:
            # Reconstruction can't reach the duration path (the alignment is
            # discrete), so give it an explicit signal: calibrate the predicted
            # total length to the ground-truth clip length (speaking-rate
            # adaptation). Per-token durations would need a forced aligner.
            dur_loss = ((duration.sum() - target_frames) / target_frames) ** 2
            loss = loss + dur_loss
        (loss / args.grad_accum).backward()

        if step % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_([style] + net_params, 5.0)
            opt.step()
            opt.zero_grad()
            sched.step()

        ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
        if step % 50 == 0 or step == 1:
            print(f"step {step:6d} | loss {loss.item():.4f} | ema {ema:.4f} | lr {sched.get_last_lr()[-1]:.2e}")

        if step % args.save_every == 0 or step == args.steps:
            ckpt = os.path.join(args.out, f"step_{step}")
            os.makedirs(ckpt, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(ckpt, "kitten_tts_finetuned.pth"))
            out_voices = {k: voices[k] for k in voices.files}
            out_voices["finetuned"] = style.detach().cpu().numpy()[None, :].repeat(512, axis=0) \
                if base.ndim == 1 else style.detach().cpu().numpy()
            np.savez(os.path.join(ckpt, "voices.npz"), **out_voices)
            print(f"saved -> {ckpt} (voice name: 'finetuned')")

    print("done.")


if __name__ == "__main__":
    main()
