"""Recurrent exchange and auxiliary readers for extended Joint checkpoints."""
import torch
from torch import nn
from torch.nn.functional import layer_norm, normalize

from loops.situation import Situation


class RecurrentSituation(Situation):
    """Route the current observation into exchange and integrate its residual over time."""

    def __init__(self, d):
        super().__init__(d)
        self.halt = nn.Linear(d, 1)
        self.joint = nn.GRU(3 * d, d, batch_first=True)
        self.project = nn.Linear(d, d, bias=False)
        self.route = nn.Linear(d, d, bias=False)
        self.feedback = None

    def _exchange(self, h, x, stop, prior=None):
        routed = self.route(x.reshape_as(h))
        if self.feedback is not None and prior is not None:
            routed = routed + self.feedback(layer_norm(prior, (h.size(-1),)))
        source = h + routed
        first = self.core.step(source, source, 0)
        out = h + self.scale * (first - source)
        done = self.halt(out.mean(1)).squeeze(-1) >= 0 if stop is None else stop(h, out)
        if done.shape != (len(h),) or done.dtype != torch.bool or done.device != h.device:
            raise ValueError("stop must return one boolean per stream on the input device")
        active = (~done).nonzero().flatten()
        if active.numel():
            z = source[active]
            second = self.core.step(z, first[active], 1)
            out = out.index_copy(0, active, h[active] + self.scale * (second - z))
        return out, 2 - done.long()

    def _fuse(self, h, out, prior=None):
        b, t, slots, d = h.shape
        u = layer_norm(h, (d,))
        features = torch.cat((u, u.mean(2, keepdim=True).expand_as(u), layer_norm(out - h, (d,))), -1)
        # Subtract the same GRU with empty history to isolate the contribution of past events.
        fresh = self.joint(features.reshape(-1, 1, 3 * d))[0].reshape_as(h)
        x = features.transpose(1, 2).reshape(b * slots, t, 3 * d)
        initial = None if prior is None else prior.reshape(1, b * slots, d)
        z = self.joint(x, initial)[0].reshape(b, slots, t, d).transpose(1, 2)
        return out + self.project(z - fresh), z[:, -1]

    def sequence(self, x, stop=None):
        previous = torch.cat((torch.zeros_like(x[:, :1]), x[:, :-1]), 1)
        h = self._run(x, previous, None)[0]
        if self.feedback is not None:
            values, depths = [], []
            prior = None
            for local, event in zip(h.reshape_as(x).unbind(1), x.unbind(1)):
                y, depth = self._exchange(local, event, stop, prior)
                value, prior = self._fuse(local[:, None], y[:, None], prior)
                values.append(value[:, 0])
                depths.append(depth)
            return torch.stack(values, 1), torch.stack(depths, 1)
        y, depth = self._exchange(h, x, stop)
        return self._fuse(h.reshape_as(x), y.reshape_as(x))[0], depth.view(x.shape[:2])

    @torch.no_grad()
    def update(self, event, state=None):
        if state is None:
            previous, hidden, prior = torch.zeros_like(event), None, None
        else:
            if len(state) != 6 or any(t.shape != event.shape for t in state[:3]):
                raise ValueError("state and event shapes must agree")
            previous, hidden, prior = state[:3]
        h, last = self._run(event[:, None], previous[:, None], hidden)
        y, depth = self._exchange(h, event, None, prior)
        value, z = self._fuse(h[:, None], y[:, None], prior)
        return event.clone(), last, z, value[:, 0], depth, prior

    @torch.no_grad()
    def read(self, state, stop=None):
        if stop is None:
            return state[3], state[4]
        h = state[1]
        y, depth = self._exchange(h, state[0], stop, state[5])
        return self._fuse(h[:, None], y[:, None], state[5])[0][:, 0], depth


class Forecast(nn.Module):
    """Predict planar motion and rank pairs of encoded observations."""

    def __init__(self, core):
        super().__init__()
        self.core = core
        d = core.memory.hidden_size
        self.enc = nn.Sequential(nn.Linear(256, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, d))
        self.head = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, 256), nn.GELU(), nn.Linear(256, 7))
        self.readout = nn.Linear(d, 1)

    def forward(self, x):
        if (x.ndim != 4 or x.shape[1] < 5 or x.shape[2:] != (2, 256)
                or not x.numel() or not x.isfinite().all()):
            raise ValueError("expected finite motion maps [batch, 4 + horizon, 2, 256]")
        states = self.core(self.enc(x))
        return self.head(states[:, 4:].flatten(2))[..., :4]

    def relation(self, x):
        d = self.readout.in_features
        if x.ndim != 3 or x.shape[1:] != (2, d) or not x.numel() or not x.isfinite().all():
            raise ValueError(f"expected finite observation pairs [batch, 2, {d}]")
        states = self.core((normalize(x, dim=-1) * d**0.5)[:, None])
        return self.readout(states[:, 0, 0]).flatten()


class World(nn.Module):
    """Encode two slots per event with a learned tag for each input domain."""

    def __init__(self, core):
        super().__init__()
        d = core.memory.hidden_size
        self.encode = nn.Sequential(nn.Linear(256, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, d))
        self.tags = nn.Parameter(torch.zeros(4, 2, d))
        self.mask = nn.Parameter(torch.zeros(d))
        self.pred = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 5 * 256))
        self.core = core

    def forward(self, x, kind, hidden=None):
        if (x.ndim != 4 or x.shape[2:] != (2, 256) or not x.numel()
                or x.device != self.tags.device or x.dtype != self.tags.dtype):
            raise ValueError("expected input [batch, time, 2, 256] on the model device and dtype")
        if (kind.shape != (len(x),) or kind.dtype not in (torch.int32, torch.int64)
                or kind.device != x.device or ((kind < 0) | (kind >= len(self.tags))).any()):
            raise ValueError("expected one integer kind in [0, 3] per stream on the input device")
        if hidden is not None and (hidden.shape != x.shape[:3] or hidden.dtype != torch.bool
                                   or hidden.device != x.device):
            raise ValueError("expected boolean hidden mask [batch, time, 2] on the input device")
        h = self.encode(x)
        if hidden is not None:
            h = torch.where(hidden[..., None], self.mask, h)
        return self.core(h + self.tags[kind][:, None])


class Sensors(nn.Module):
    """Reuse the Joint encoders on normalized video and audio chunks."""

    def __init__(self, joint, center):
        super().__init__()
        self.core = joint.core
        self.video, self.audio = joint._reader.video, joint._reader.audio
        d = self.core.memory.hidden_size
        if center.shape != (6, 2, d) or not center.isfinite().all():
            raise ValueError("invalid sensor center")
        self.register_buffer("center", center)
        self.pred = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, 256), nn.GELU(), nn.Linear(256, 256))
            for _ in range(4)
        )

    def encode(self, video, audio):
        return torch.stack((self.video(video.flatten(2)), self.audio(audio.flatten(2))), 2)

    def rounds(self, x):
        """Return the two fixed-depth sequences, including recurrent fusion in both."""
        return tuple(self.core.sequence(x, lambda h, _: h.new_full((len(h),), early, dtype=torch.bool))[0]
                     for early in (True, False))


class ObservationReader(nn.Module):
    """Observation adapters and two-slot readout. Joint supplies the shared core."""

    def __init__(self, d):
        super().__init__()
        self.input = nn.Linear(8, d, bias=False)
        self.register_buffer("mean", torch.zeros(2, d))
        self.register_buffer("scale", torch.ones(2, d))
        self.decoder = nn.Sequential(
            nn.Linear(2 * d, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 8)
        )
        self.sensors = nn.ModuleDict({
            name: nn.Sequential(
                nn.Unflatten(1, (1, 24, 24)), nn.Conv2d(1, 12, 5, 2, 2), nn.GroupNorm(3, 12), nn.GELU(),
                nn.Conv2d(12, 24, 3, 2, 1), nn.GroupNorm(4, 24), nn.GELU(), nn.Flatten(), nn.Linear(864, 8),
            ) for name in ("touch", "image")
        })
        self.pen = nn.Sequential(
            nn.Linear(2, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 576)
        )

    def _valid(self, x):
        return (x.numel() > 0 and x.device == self.mean.device and x.dtype == self.mean.dtype
                and torch.isfinite(x).all())

    def encode(self, maps, sensor):
        """Encode normalized contact maps or projected silhouettes for recall."""
        if sensor not in self.sensors:
            raise ValueError("expected touch or image")
        if (maps.shape[1:] != (1, 24, 24) or not self._valid(maps)
                or (maps < 0).any() or (maps > 1).any()):
            raise ValueError("expected normalized maps [batch, 1, 24, 24] in [0, 1]")
        return nn.functional.normalize(self.sensors[sensor](maps.flatten(1)), dim=-1)

    def pen_image(self, points):
        """Project 32 normalized points per trace into arithmetic input maps."""
        from loops.joint import normalize_digits

        if (points.shape[1:] != (32, 2) or not self._valid(points)
                or points.dtype != torch.float32 or (points.abs() > 1).any()):
            raise ValueError("expected float32 points [batch, 32, 2] in [-1, 1]")
        ink = self.pen(points).amax(1).reshape(-1, 1, 24, 24).sigmoid()
        return normalize_digits(ink)

    def forward(self, core, events):
        if events.ndim != 4 or events.shape[2:] != (2, 8) or not self._valid(events):
            raise ValueError("expected finite observations [batch, time, 2, 8]")
        slots = core(self.input(events))[:, -1]
        return self.decoder(((slots - self.mean) * self.scale).flatten(1))
