# KittenTTS PyTorch model definition.
#
# KittenTTS (KittenML/kitten-tts-nano-0.8) is a StyleTTS2-style architecture,
# structurally identical to hexgrad/kokoro's KModel but with smaller dimensions
# (~14M params): ALBERT phoneme encoder -> prosody predictor (duration/F0/energy)
# -> text encoder -> iSTFTNet decoder. This module rebuilds that graph in
# PyTorch so the released ONNX weights become trainable again.
import json
import torch
import torch.nn as nn
from transformers import AlbertConfig

from .istftnet import Decoder
from .modules import CustomAlbert, ProsodyPredictor, TextEncoder

# Configuration reverse-engineered from kitten_tts_nano_v0_8.onnx
NANO_CONFIG = {
    "n_token": 178,
    "hidden_dim": 128,
    "style_dim": 128,
    "n_layer": 2,
    "max_dur": 50,
    "dropout": 0.1,
    "text_encoder_kernel_size": 5,
    "sample_rate": 24000,
    "plbert": {
        "embedding_size": 128,
        "hidden_size": 768,
        "num_attention_heads": 12,
        "intermediate_size": 2048,
        "max_position_embeddings": 512,
        "num_hidden_layers": 12,
        "hidden_act": "gelu_new",
    },
    "istftnet": {
        "upsample_kernel_sizes": [20, 12],
        "upsample_rates": [10, 6],
        "gen_istft_hop_size": 5,
        "gen_istft_n_fft": 20,
        "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5]],
        "resblock_kernel_sizes": [3, 3],
        "upsample_initial_channel": 256,
        "decoder_dim": 256,
        "asr_res_dim": 64,
    },
}


class KittenModel(nn.Module):
    """PyTorch reimplementation of the KittenTTS nano acoustic model.

    forward_with_tokens(input_ids, ref_s, speed) -> (waveform, pred_dur)
    mirrors the ONNX graph inputs/outputs exactly.
    """

    def __init__(self, config: dict = None):
        super().__init__()
        config = dict(NANO_CONFIG if config is None else config)
        self.config = config
        self.sample_rate = config.get("sample_rate", 24000)
        albert_cfg = AlbertConfig(vocab_size=config["n_token"], **config["plbert"])
        self.bert = CustomAlbert(albert_cfg, add_pooling_layer=False)
        self.bert_encoder = nn.Linear(albert_cfg.hidden_size, config["hidden_dim"])
        self.context_length = albert_cfg.max_position_embeddings
        self.predictor = ProsodyPredictor(
            style_dim=config["style_dim"], d_hid=config["hidden_dim"],
            nlayers=config["n_layer"], max_dur=config["max_dur"], dropout=config["dropout"],
        )
        self.text_encoder = TextEncoder(
            channels=config["hidden_dim"], kernel_size=config["text_encoder_kernel_size"],
            depth=config["n_layer"], n_symbols=config["n_token"],
        )
        self.decoder = Decoder(
            dim_in=config["hidden_dim"], style_dim=config["style_dim"], dim_out=None,
            sampling_rate=self.sample_rate, **config["istftnet"],
        )

    @property
    def device(self):
        return self.bert_encoder.weight.device

    @classmethod
    def from_pretrained(cls, checkpoint_path: str, config: dict = None, map_location="cpu"):
        model = cls(config)
        state = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
        if "state_dict" in state:
            state = state["state_dict"]
        missing, unexpected = model.load_state_dict(state, strict=False)
        allowed_missing = {k for k in missing if k.endswith("position_ids") or ".stft." in k}
        real_missing = set(missing) - allowed_missing
        if real_missing or unexpected:
            raise RuntimeError(f"Checkpoint mismatch. missing={sorted(real_missing)} unexpected={sorted(unexpected)}")
        model.eval()
        return model

    def set_deterministic_noise(self, deterministic: bool = True):
        """Zero the sine-source random phase/noise (for ONNX parity tests)."""
        self.decoder.generator.m_source.l_sin_gen.deterministic = deterministic

    def build_alignment(self, pred_dur: torch.Tensor, n_tokens: int) -> torch.Tensor:
        indices = torch.repeat_interleave(torch.arange(n_tokens, device=self.device), pred_dur)
        pred_aln_trg = torch.zeros((n_tokens, indices.shape[0]), device=self.device)
        pred_aln_trg[indices, torch.arange(indices.shape[0])] = 1
        return pred_aln_trg.unsqueeze(0)

    @torch.no_grad()
    def forward_with_tokens(self, input_ids: torch.LongTensor, ref_s: torch.FloatTensor, speed: float = 1.0):
        input_lengths = torch.full(
            (input_ids.shape[0],), input_ids.shape[-1],
            device=input_ids.device, dtype=torch.long,
        )
        text_mask = torch.arange(input_lengths.max()).unsqueeze(0).expand(input_lengths.shape[0], -1).type_as(input_lengths)
        text_mask = torch.gt(text_mask + 1, input_lengths.unsqueeze(1)).to(self.device)

        bert_dur = self.bert(input_ids, attention_mask=(~text_mask).int())
        d_en = self.bert_encoder(bert_dur).transpose(-1, -2)
        s = ref_s[:, 128:]
        d = self.predictor.text_encoder(d_en, s, input_lengths, text_mask)
        x, _ = self.predictor.lstm(d)
        duration = self.predictor.duration_proj(x)
        duration = torch.sigmoid(duration).sum(axis=-1) / speed
        pred_dur = torch.round(duration).clamp(min=1).long().squeeze(0)
        pred_aln_trg = self.build_alignment(pred_dur, input_ids.shape[1])
        en = d.transpose(-1, -2) @ pred_aln_trg
        F0_pred, N_pred = self.predictor.F0Ntrain(en, s)
        t_en = self.text_encoder(input_ids, input_lengths, text_mask)
        asr = t_en @ pred_aln_trg
        audio = self.decoder(asr, F0_pred, N_pred, ref_s[:, :128]).squeeze()
        return audio, pred_dur

    forward = forward_with_tokens

    def train_forward(self, input_ids: torch.LongTensor, ref_s: torch.FloatTensor,
                      target_frames: int = None, speed: float = 1.0):
        """Differentiable forward pass for finetuning (batch size 1).

        Same computation as forward_with_tokens but without no_grad, and with
        the predicted durations optionally rescaled so the synthesized audio
        length matches `target_frames` (= len(target_audio) // samples_per_frame,
        samples_per_frame = prod(upsample_rates) * gen_istft_hop_size = 300).
        This lets reconstruction losses against ground-truth audio line up
        without an external forced aligner.
        """
        input_lengths = torch.full(
            (input_ids.shape[0],), input_ids.shape[-1],
            device=input_ids.device, dtype=torch.long,
        )
        text_mask = torch.arange(input_lengths.max()).unsqueeze(0).expand(input_lengths.shape[0], -1).type_as(input_lengths)
        text_mask = torch.gt(text_mask + 1, input_lengths.unsqueeze(1)).to(self.device)

        bert_dur = self.bert(input_ids, attention_mask=(~text_mask).int())
        d_en = self.bert_encoder(bert_dur).transpose(-1, -2)
        s = ref_s[:, 128:]
        d = self.predictor.text_encoder(d_en, s, input_lengths, text_mask)
        x, _ = self.predictor.lstm(d)
        duration = self.predictor.duration_proj(x)
        duration = torch.sigmoid(duration).sum(axis=-1) / speed

        with torch.no_grad():
            dur = duration.squeeze(0)
            if target_frames is not None:
                dur = dur * (target_frames / dur.sum().clamp(min=1e-6))
            pred_dur = torch.round(dur).clamp(min=1).long()
            if target_frames is not None:  # fix rounding drift on the longest token
                diff = int(target_frames - pred_dur.sum().item())
                if diff != 0:
                    idx = torch.argmax(pred_dur)
                    pred_dur[idx] = max(1, pred_dur[idx] + diff)
            pred_aln_trg = self.build_alignment(pred_dur, input_ids.shape[1])

        en = d.transpose(-1, -2) @ pred_aln_trg
        F0_pred, N_pred = self.predictor.F0Ntrain(en, s)
        t_en = self.text_encoder(input_ids, input_lengths, text_mask)
        asr = t_en @ pred_aln_trg
        audio = self.decoder(asr, F0_pred, N_pred, ref_s[:, :128]).squeeze(0)
        return audio.squeeze(0) if audio.dim() > 1 else audio, duration.squeeze(0), pred_dur

    @property
    def samples_per_frame(self):
        import math
        i = self.config["istftnet"]
        return math.prod(i["upsample_rates"]) * i["gen_istft_hop_size"]


class KittenTTS:
    """High-level text-to-speech wrapper (phonemizer frontend + voices),
    API-compatible with the original `kittentts` ONNX package."""

    AVAILABLE_VOICES = [
        "expr-voice-2-m", "expr-voice-2-f", "expr-voice-3-m", "expr-voice-3-f",
        "expr-voice-4-m", "expr-voice-4-f", "expr-voice-5-m", "expr-voice-5-f",
    ]

    def __init__(self, model: KittenModel, voices_path: str, speed_priors: dict = None,
                 voice_aliases: dict = None):
        import numpy as np
        from .text import TextFrontend
        self.model = model
        self.voices = np.load(voices_path)
        self.available_voices = list(self.voices.files)
        self.frontend = TextFrontend()
        self.speed_priors = speed_priors or {}
        self.voice_aliases = voice_aliases or {}

    @classmethod
    def from_files(cls, checkpoint_path: str, voices_path: str, config_path: str = None):
        config, speed_priors, voice_aliases = None, None, None
        if config_path:
            with open(config_path) as f:
                config = json.load(f)
            speed_priors = config.pop("speed_priors", None)
            voice_aliases = config.pop("voice_aliases", None)
        model = KittenModel.from_pretrained(checkpoint_path, config=config)
        return cls(model, voices_path, speed_priors=speed_priors, voice_aliases=voice_aliases)

    def _ref_style(self, text: str, voice: str) -> torch.Tensor:
        voice = self.voice_aliases.get(voice, voice)
        if voice not in self.available_voices:
            raise ValueError(f"Voice '{voice}' not available. Choose from: {self.available_voices}")
        ref_id = min(len(text), self.voices[voice].shape[0] - 1)
        return torch.from_numpy(self.voices[voice][ref_id:ref_id + 1]).float()

    @torch.no_grad()
    def generate(self, text: str, voice: str = "expr-voice-5-m", speed: float = 1.0):
        canonical = self.voice_aliases.get(voice, voice)
        speed = speed * self.speed_priors.get(canonical, 1.0)
        tokens = self.frontend(text)
        input_ids = torch.LongTensor([tokens]).to(self.model.device)
        ref_s = self._ref_style(text, voice).to(self.model.device)
        audio, _ = self.model.forward_with_tokens(input_ids, ref_s, speed)
        audio = audio.cpu().numpy()
        return audio[..., :-5000]  # same trailing trim as the ONNX package

    def generate_to_file(self, text: str, output_path: str, voice: str = "expr-voice-5-m",
                         speed: float = 1.0):
        import soundfile as sf
        audio = self.generate(text, voice, speed)
        sf.write(output_path, audio, self.model.sample_rate)
