"""Experimental isolated spoken-digit encoder for a closed ten-class vocabulary."""

import torch
from torch import nn


class DigitAudio(nn.Module):
    """Classify unstandardized log spectra from individual 16 kHz mono recordings."""

    def __init__(self, mean, scale):
        super().__init__()
        for name, value in (("mean", mean), ("scale", scale)):
            if value.shape != (2,) or value.dtype != torch.float32 or not value.isfinite().all():
                raise ValueError("expected one finite float32 value for each of two channels")
            self.register_buffer(name, value.detach().clone())
        if not (scale > 0).all():
            raise ValueError("expected positive channel scales")

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                                 nn.GELU(), nn.MaxPool2d(2))

        self.net = nn.Sequential(block(2, 32), block(32, 64), block(64, 96),
                                 nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(), nn.Linear(864, 10))
        self.to(mean.device)

    @staticmethod
    def features(spectra):
        """Map [batch, 32, 64] spectra to level-normalized and time-centered channels."""
        if (spectra.ndim != 3 or spectra.shape[1:] != (32, 64) or not len(spectra)
                or spectra.dtype != torch.float32 or not spectra.isfinite().all() or (spectra < 0).any()):
            raise ValueError("expected finite nonnegative float32 spectra [batch, 32, 64]")
        amplitude = spectra[..., :28].expm1()
        rms = amplitude.square().mean((1, 2), keepdim=True).sqrt()
        if not rms.isfinite().all() or (rms == 0).any():
            raise ValueError("expected finite, nonzero energy in the lower 28 bands")
        amplitude = amplitude / rms.clamp_min(1e-5) * 10
        power = amplitude.square().mean(2)
        active = power > .01 * power.amax(1, keepdim=True)
        # Keep one frame on each side of the active span.
        start = (active.int().argmax(1) - 1).clamp_min(0)
        end = (32 - active.flip(1).int().argmax(1)).clamp_max(31)
        at = start[:, None] + (end - start)[:, None] * torch.linspace(0, 1, 32, dtype=spectra.dtype, device=spectra.device)
        ids = torch.arange(len(spectra), device=spectra.device)[:, None]
        z = amplitude.log1p()
        z = torch.lerp(z[ids, at.long()], z[ids, at.ceil().long()], (at - at.floor())[:, :, None])
        return torch.stack((z, z - z.mean(1, keepdim=True)), 1)

    def forward(self, spectra):
        """Return ten logits in digit order for each recording."""
        x = self.features(spectra)
        return self.net((x - self.mean[:, None, None]) / self.scale[:, None, None])

    def encode(self, spectra, codebook):
        """Select one embedding per prediction from the target solver's digit table."""
        if (codebook.shape != (10, 96) or not codebook.is_floating_point()
                or codebook.device != spectra.device or not codebook.isfinite().all()):
            raise ValueError("expected a finite [10, 96] digit table on the input device")
        return codebook[self(spectra).argmax(1)]

    def save(self, path):
        torch.save(dict(format="tessera-digit-audio-1", state=self.state_dict()), path)

    @classmethod
    def load(cls, path):
        data = torch.load(path, weights_only=True, map_location="cpu")
        if data.get("format") != "tessera-digit-audio-1":
            raise ValueError("unknown digit audio checkpoint")
        state = data["state"]
        model = cls(state["mean"], state["scale"])
        model.load_state_dict(state, strict=True)
        return model.eval()
