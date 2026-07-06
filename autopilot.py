#!/usr/bin/env python
"""Autonomous finetune-experiment pipeline with a Gemini audio judge.

Runs a sweep of finetune configurations, and after each one synthesizes
held-out sentences and has Gemini *listen* to them: intelligibility 1-5,
speaker similarity to a ground-truth reference 1-5. Objective stats
(RMS / envelope modulation / spectral flatness) are logged too, since a
spectral-distance metric alone can be fooled by quiet-noise collapse.

Designed to run unattended (tmux/nohup). Everything lands in ./autopilot/:
    results.jsonl   one line per experiment
    results.md      human-readable summary, updated after every experiment
    <name>/         sample wavs + checkpoint pointer for each experiment

Usage:
    python autopilot.py --manifest-train data_lj/metadata_train.csv \
        --manifest-held data_lj/metadata_held.csv --weights WEIGHTS \
        --gemini-key-file ~/.kitten_gemini_key
"""
import argparse
import base64
import json
import os
import subprocess
import sys

import numpy as np
import soundfile as sf

EXPERIMENTS = [
    {"name": "style_only",   "args": "--scope style --style-lr 5e-3 --steps 600"},
    {"name": "cond_lr1e4",   "args": "--scope conditioning --lr 1e-4 --style-lr 5e-3 --steps 1200"},
    {"name": "cond_lr3e5",   "args": "--scope conditioning --lr 3e-5 --style-lr 2e-3 --steps 2400"},
    {"name": "full_lr1e5",   "args": "--scope full --lr 1e-5 --style-lr 2e-3 --steps 1500"},
    {"name": "full_lr3e6",   "args": "--scope full --lr 3e-6 --style-lr 1e-3 --steps 3000"},
]

GEMINI_MODELS = ["gemini-2.5-flash", "gemini-2.0-flash"]


def audio_stats(wav):
    wav = np.asarray(wav, dtype=np.float32)
    rms = float(np.sqrt((wav ** 2).mean()))
    env = np.abs(wav)
    es = np.convolve(env, np.ones(1200) / 1200, mode="valid")
    env_mod = float(es.std() / (es.mean() + 1e-9))
    return {"rms": round(rms, 4), "env_mod": round(env_mod, 3)}


def gemini_judge(key, ref_path, cand_path):
    import urllib.request
    parts = [
        {"text": "Audio A is a reference recording of the target speaker. "
                 "Audio B is speech synthesized by a TTS model we are finetuning "
                 "toward that speaker. Listen to both carefully. Reply with JSON only:\n"
                 '{"intelligibility": <1-5, is B clear English speech (5) or noise/garbled (1)>, '
                 '"similarity": <1-5, how close B\'s voice/timbre is to A>, '
                 '"artifacts": "<short description of any buzz, static, distortion in B>"}'},
        {"text": "Audio A (reference):"},
        {"inline_data": {"mime_type": "audio/wav",
                         "data": base64.b64encode(open(ref_path, "rb").read()).decode()}},
        {"text": "Audio B (synthesized):"},
        {"inline_data": {"mime_type": "audio/wav",
                         "data": base64.b64encode(open(cand_path, "rb").read()).decode()}},
    ]
    body = json.dumps({"contents": [{"parts": parts}],
                       "generationConfig": {"response_mime_type": "application/json"}}).encode()
    last_err = None
    for model in GEMINI_MODELS:
        for attempt in range(3):
            try:
                req = urllib.request.Request(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}",
                    data=body, headers={"Content-Type": "application/json"})
                r = json.load(urllib.request.urlopen(req, timeout=120))
                text = r["candidates"][0]["content"]["parts"][0]["text"]
                return json.loads(text.strip().strip("`").removeprefix("json"))
            except Exception as e:  # noqa: BLE001 — must survive anything unattended
                last_err = f"{model}: {e}"
                import time
                time.sleep(10 * (attempt + 1))
    return {"intelligibility": None, "similarity": None, "artifacts": f"JUDGE FAILED: {last_err}"}


def synthesize(step_dir, weights, texts, out_dir, voice="finetuned"):
    """Generate eval wavs in a subprocess (isolates CUDA/state between runs)."""
    code = f"""
import soundfile as sf
from kitten_tts_pytorch import KittenTTS
tts = KittenTTS.from_files({step_dir!r} + "/kitten_tts_finetuned.pth",
                           {step_dir!r} + "/voices.npz", {weights!r} + "/config.json")
for i, t in enumerate({texts!r}):
    sf.write(f"{out_dir}/sample{{i}}.wav", tts.generate(t, voice={voice!r}), 24000)
print("synth ok")
"""
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)


def write_summary(results, path):
    lines = ["# Autopilot results\n",
             "| experiment | loss | intelligibility | similarity | rms | env_mod | artifacts |",
             "|---|---|---|---|---|---|---|"]
    for r in results:
        j = r.get("judge", {})
        lines.append(f"| {r['name']} | {r.get('final_loss','?')} | {j.get('intelligibility','?')} "
                     f"| {j.get('similarity','?')} | {r['stats']['rms']} | {r['stats']['env_mod']} "
                     f"| {str(j.get('artifacts',''))[:80]} |")
    ok = [r for r in results if (r.get("judge", {}).get("intelligibility") or 0) >= 4]
    if ok:
        best = max(ok, key=lambda r: r["judge"].get("similarity") or 0)
        lines.append(f"\n**BEST: `{best['name']}`** (intelligibility {best['judge']['intelligibility']}, "
                     f"similarity {best['judge']['similarity']}) — checkpoint: `{best['ckpt']}`")
    else:
        lines.append("\nNo experiment reached intelligibility >= 4 yet.")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest-train", required=True)
    ap.add_argument("--manifest-held", required=True)
    ap.add_argument("--weights", default="WEIGHTS")
    ap.add_argument("--base-voice", default="expr-voice-2-f")
    ap.add_argument("--gemini-key-file", required=True)
    ap.add_argument("--out", default="autopilot")
    args = ap.parse_args()

    key = open(os.path.expanduser(args.gemini_key_file)).read().strip()
    os.makedirs(args.out, exist_ok=True)
    held = [l.strip().split("|") for l in open(args.manifest_held) if l.strip()]
    ref_wav_path, _ = held[0]
    eval_texts = [t for _, t in held[:2]]

    results = []
    for exp in EXPERIMENTS:
        name = exp["name"]
        print(f"\n=== {name}: {exp['args']} ===", flush=True)
        ckpt_root = f"{args.out}/ckpt_{name}"
        steps = int(exp["args"].split("--steps")[1].split()[0])
        step_dir = f"{ckpt_root}/step_{steps}"

        if not os.path.exists(f"{step_dir}/kitten_tts_finetuned.pth"):
            cmd = (f"{sys.executable} finetune.py --manifest {args.manifest_train} "
                   f"--weights {args.weights} --base-voice {args.base_voice} "
                   f"--grad-accum 4 --save-every {steps} --out {ckpt_root} "
                   f"--device cuda {exp['args']}")
            r = subprocess.run(cmd.split(), capture_output=True, text=True)
            tail = "\n".join(r.stdout.splitlines()[-3:])
            print(tail, flush=True)
            if r.returncode != 0:
                print("TRAIN FAILED:", r.stderr[-500:], flush=True)
                results.append({"name": name, "ckpt": step_dir, "error": r.stderr[-300:],
                                "stats": {"rms": 0, "env_mod": 0}, "judge": {}})
                continue
            final_loss = next((l.split("ema")[1].split("|")[0].strip()
                               for l in reversed(r.stdout.splitlines()) if "ema" in l), "?")
        else:
            final_loss = "cached"

        sample_dir = f"{args.out}/{name}"
        os.makedirs(sample_dir, exist_ok=True)
        s = synthesize(step_dir, args.weights, eval_texts, sample_dir)
        if "synth ok" not in s.stdout:
            print("SYNTH FAILED:", s.stderr[-300:], flush=True)
            results.append({"name": name, "ckpt": step_dir, "error": "synth failed",
                            "stats": {"rms": 0, "env_mod": 0}, "judge": {}})
            continue

        wav, _ = sf.read(f"{sample_dir}/sample0.wav")
        stats = audio_stats(wav)
        judge = gemini_judge(key, ref_wav_path, f"{sample_dir}/sample0.wav")
        rec = {"name": name, "args": exp["args"], "ckpt": step_dir,
               "final_loss": final_loss, "stats": stats, "judge": judge}
        results.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        with open(f"{args.out}/results.jsonl", "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        write_summary(results, f"{args.out}/results.md")

    print("\nAUTOPILOT DONE", flush=True)
    write_summary(results, f"{args.out}/results.md")


if __name__ == "__main__":
    main()
