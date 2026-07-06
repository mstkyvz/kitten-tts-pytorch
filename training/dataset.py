# Dataset for finetuning: LJSpeech-style metadata (wav_path|text) or a JSONL
# manifest with {"audio": ..., "text": ...} rows. Audio is resampled to 24 kHz
# mono; text goes through the same espeak frontend as inference.
import json
import os

import torch
from torch.utils.data import Dataset


class TTSDataset(Dataset):
    def __init__(self, manifest: str, sample_rate: int = 24000, max_seconds: float = 20.0):
        import torchaudio  # noqa: F401 (fail early if missing)
        from kitten_tts_pytorch.text import TextFrontend
        self.sample_rate = sample_rate
        self.max_samples = int(max_seconds * sample_rate)
        self.frontend = TextFrontend()
        self.items = []
        root = os.path.dirname(os.path.abspath(manifest))
        with open(manifest, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if manifest.endswith(".jsonl"):
                    row = json.loads(line)
                    audio, text = row["audio"], row["text"]
                else:  # LJSpeech: path|text  (or path|text|normalized_text)
                    parts = line.split("|")
                    audio, text = parts[0], parts[-1]
                if not os.path.isabs(audio):
                    audio = os.path.join(root, audio)
                self.items.append((audio, text))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        import soundfile as sf
        import torchaudio
        path, text = self.items[idx]
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        wav = torch.from_numpy(data.T).mean(dim=0)
        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, self.sample_rate)
        wav = wav[: self.max_samples]
        tokens = torch.LongTensor(self.frontend(text))
        return {"tokens": tokens, "wav": wav, "text": text, "path": path}
