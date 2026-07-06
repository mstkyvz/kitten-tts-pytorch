# Reconstruction losses for finetuning (multi-resolution STFT + log-mel L1),
# standard HiFiGAN/StyleTTS2-style objectives.
import torch
import torch.nn as nn
import torch.nn.functional as F


class STFTLoss(nn.Module):
    def __init__(self, n_fft, hop, win):
        super().__init__()
        self.n_fft, self.hop, self.win = n_fft, hop, win
        self.register_buffer("window", torch.hann_window(win))

    def forward(self, x, y):
        sx = torch.stft(x, self.n_fft, self.hop, self.win, window=self.window, return_complex=True).abs()
        sy = torch.stft(y, self.n_fft, self.hop, self.win, window=self.window, return_complex=True).abs()
        sc = torch.norm(sy - sx, p="fro") / torch.norm(sy, p="fro").clamp(min=1e-8)
        mag = F.l1_loss(torch.log(sx.clamp(min=1e-5)), torch.log(sy.clamp(min=1e-5)))
        return sc + mag


class MultiResolutionSTFTLoss(nn.Module):
    def __init__(self, resolutions=((1024, 256, 1024), (2048, 512, 2048), (512, 128, 512))):
        super().__init__()
        self.losses = nn.ModuleList([STFTLoss(*r) for r in resolutions])

    def forward(self, x, y):
        n = min(x.shape[-1], y.shape[-1])
        x, y = x[..., :n], y[..., :n]
        return sum(l(x, y) for l in self.losses) / len(self.losses)


class MelLoss(nn.Module):
    def __init__(self, sample_rate=24000, n_fft=1024, hop=256, n_mels=80):
        super().__init__()
        import torchaudio
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate, n_fft=n_fft, hop_length=hop, n_mels=n_mels, power=1.0)

    def forward(self, x, y):
        n = min(x.shape[-1], y.shape[-1])
        x, y = x[..., :n], y[..., :n]
        mx = torch.log(self.mel(x).clamp(min=1e-5))
        my = torch.log(self.mel(y).clamp(min=1e-5))
        return F.l1_loss(mx, my)
