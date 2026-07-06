# KittenTTS — 100% PyTorch

A **pure-PyTorch** reimplementation of [KittenML/KittenTTS](https://github.com/KittenML/KittenTTS)
(`kitten-tts-nano-0.8`, ~14M params), reconstructed op-by-op from the ONNX release —
so the model becomes **trainable / fine-tunable** again. No `onnxruntime` in the
inference path.

KittenTTS turns out to be a StyleTTS2-family architecture (same lineage as
[Kokoro](https://github.com/hexgrad/kokoro), with smaller dimensions):

```
input_ids ─ ALBERT (12L, h=768) ─ bert_encoder ─ DurationEncoder ─ duration_proj  ─ durations
                                                └────────┬─ shared LSTM ─ F0 / N blocks
input_ids ─ TextEncoder (CNN×2 + BiLSTM) ─ @alignment ──┴─ iSTFTNet Decoder ─ 24 kHz audio
style (256-d = 128 decoder ⊕ 128 prosody) feeds every AdaIN
```

## Parity with the ONNX release

`verify_parity.py` patches the two stochastic ops (SineGen phase/noise) to zero in
**both** backends and compares stage by stage:

| check | result |
|---|---|
| predicted durations | **exact integer match** |
| prosody/text intermediates (`en`, `asr`, `F0`, `N`) | max rel. err ≤ 1.2e-5 |
| full network, harmonic source injected | **corr = 1.00000000**, max diff 3e-5 |
| free-running waveform | corr ≈ 0.98, log-spectral distance 0.14 |

The last row is *not* an implementation gap: the harmonic source phase is a
float32 `sin(cumsum(f0) × 300)` reaching ~1e5 radians, where float32 itself
carries ~1e-2 rad quantization error — two runtimes can never agree bit-exactly
there. With that op's input equalized, every layer of the network (ALBERT,
predictor, text encoder, decoder, iSTFT) is numerically faithful.

## Install

```bash
pip install -r requirements.txt
# espeak-ng is bundled via espeakng-loader; on Linux you may prefer: apt install espeak-ng
```

## Convert the ONNX weights

```bash
python convert_to_pytorch.py          # downloads KittenML/kitten-tts-nano-0.8 from HF
# -> WEIGHTS/kitten_tts_nano_v0_8.pth, WEIGHTS/voices.npz, WEIGHTS/config.json
python verify_parity.py --onnx <path/to/kitten_tts_nano_v0_8.onnx> --voices WEIGHTS/voices.npz
```

## Inference

```bash
python inference.py --text "Hello from PyTorch." --voice expr-voice-2-f --out out.wav
```

```python
from kitten_tts_pytorch import KittenTTS
tts = KittenTTS.from_files("WEIGHTS/kitten_tts_nano_v0_8.pth", "WEIGHTS/voices.npz", "WEIGHTS/config.json")
audio = tts.generate("Hello from PyTorch.", voice="expr-voice-2-f")   # 24 kHz float np array
```

Voices: `expr-voice-{2,3,4,5}-{m,f}` (aliases: Bella, Jasper, Luna, Bruno, Rosie, Hugo, Kiki, Leo).

## Finetune (voice cloning / domain adaptation)

A **working** end-to-end loop, alignment-free:

```bash
python finetune.py --manifest data/metadata.csv --weights WEIGHTS \
    --base-voice expr-voice-2-f --steps 2000 --out ckpt_myvoice
```

* `metadata.csv` is LJSpeech style (`wav_path|text`), or a `.jsonl` with `{"audio","text"}`.
* Durations come from the model's own duration predictor, rescaled to match each
  ground-truth clip length (300 samples/frame) — no MFA/forced aligner needed.
* Losses: multi-resolution STFT + log-mel L1.
* A learnable 256-d style vector (init from `--base-voice`) is optimized jointly and
  saved into `voices.npz` under the name **`finetuned`**; ALBERT and the duration
  path stay frozen by default (`--train-duration` unfreezes pacing,
  `--freeze-model` optimizes only the style vector for tiny datasets).

```python
tts = KittenTTS.from_files("ckpt_myvoice/step_2000/kitten_tts_finetuned.pth",
                           "ckpt_myvoice/step_2000/voices.npz", "WEIGHTS/config.json")
audio = tts.generate("New voice!", voice="finetuned")
```

Note: the released weights have weight-norm folded in, so convs are plain
`Conv1d`. For long trainings you can re-attach weight norm:
`from kitten_tts_pytorch.istftnet import apply_weight_norm; apply_weight_norm(model.decoder)`.

## Reverse-engineered nano-0.8 config

`n_token=178, hidden_dim=128, style_dim=128, n_layer=2, max_dur=50`;
ALBERT `12×(h=768, heads=12, ffn=2048, emb=128)`, gelu_new;
iSTFTNet `ups=[10,6] k=[20,12], resblocks k=[3,3] d=[1,3,5], ch0=256, n_fft=20, hop=5` → 300 samples/frame @ 24 kHz.
(Full dict: `kitten_tts_pytorch/model.py::NANO_CONFIG`.)

## Repo layout

```
kitten_tts_pytorch/     model.py (KittenModel/KittenTTS) · modules.py · istftnet.py
                        custom_stft.py · text.py · convert.py (ONNX→state_dict)
convert_to_pytorch.py   download + convert CLI
inference.py            TTS CLI
verify_parity.py        staged ONNX↔PyTorch parity proof
finetune.py             working finetune loop (style + decoder + F0/N + text encoder)
training/               dataset.py (LJSpeech/JSONL) · losses.py (MR-STFT, mel)
```

## Credits

* [KittenML/KittenTTS](https://github.com/KittenML/KittenTTS) — original model & weights (Apache-2.0)
* [yl4579/StyleTTS2](https://github.com/yl4579/StyleTTS2) (MIT) and
  [hexgrad/kokoro](https://github.com/hexgrad/kokoro) (Apache-2.0) — module implementations
  this port is adapted from
* Inspired by [yentur/supertonic-v3-pytorch](https://github.com/yentur/supertonic-v3-pytorch)
  (same idea for Supertonic)
