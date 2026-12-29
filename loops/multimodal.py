"""Experimental four-modality reader sharing the dialogue Situation and Exchange weights."""
import torch
from torch import nn

from baseline.stream import Stream
from loops.unified import Unified


def sensor(width, d):
    return nn.Sequential(nn.Linear(width, 256), nn.LayerNorm(256), nn.GELU(),
                         nn.Linear(256, d), nn.LayerNorm(d))


class Multimodal(Unified):
    """GRID video/audio windows, GQA pooled image features and text, plus Unified."""

    format_id = "tessera-mm-1"

    def __init__(self, stream, idf, unknown, stats, vocabulary):
        super().__init__(stream, idf, unknown)
        self.stream.requires_grad_(True)
        d = stream.dialogue.slot.size(-1)
        if len(vocabulary) != 512 or len(set(vocabulary)) != 512:
            raise ValueError("expected 512 distinct forecast words")
        self.vocabulary = vocabulary
        for i, ((mean, scale), size) in enumerate(zip(stats, (256, 96, 768), strict=True)):
            if (mean.shape != (size,) or scale.shape != mean.shape or not mean.isfinite().all()
                    or not scale.isfinite().all() or not (scale > 0).all()):
                raise ValueError("invalid input statistics")
            self.register_buffer(f"mean{i}", mean)
            self.register_buffer(f"scale{i}", scale)
        self.video = sensor(12*256, d)
        self.audio = sensor(12*96, d)
        self.image = sensor(768, d)
        self.question = nn.EmbeddingBag(32768, 128, mode="sum", padding_idx=0)
        self.language = sensor(128, d)
        self.transcript = nn.Sequential(nn.LayerNorm(2*d), nn.Linear(2*d, 12))
        self.binary = nn.Sequential(nn.LayerNorm(2*d), nn.Linear(2*d, 2))
        self.future = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 512))
        self.to(stream.dialogue.slot)

    def reason(self, slots):
        return self.stream.dialogue.core(slots)

    def speech(self, video, audio):
        """Return parallel word logits for each completed group of 12 frames."""
        if video is None and audio is None:
            raise ValueError("missing both channels")
        v = a = None
        if video is not None:
            if video.ndim != 4 or video.shape[2:] != (12, 256):
                raise ValueError("expected video [batch, chunks, 12, 256]")
            v = self.video(((video-self.mean0)/self.scale0).flatten(2))
        if audio is not None:
            if audio.ndim != 4 or audio.shape[2:] != (12, 96):
                raise ValueError("expected audio [batch, chunks, 12, 96]")
            a = self.audio(((audio-self.mean1)/self.scale1).flatten(2))
        if v is None:
            v = torch.zeros_like(a)
        if a is None:
            a = torch.zeros_like(v)
        if v.shape != a.shape:
            raise ValueError("unaligned channels")
        h = self.reason(torch.stack((v, a), 2))
        return self.transcript(h.flatten(2)).unflatten(-1, (3, 4))

    def answer(self, image, question):
        """Binary answer from a pooled image and hashed question token IDs."""
        if (image.ndim != 2 or image.size(1) != 768 or not image.is_floating_point()
                or question.ndim != 2 or question.size(0) != image.size(0)
                or question.dtype not in (torch.int16, torch.int32, torch.int64)):
            raise ValueError("expected image [batch, 768] and integer questions [batch, tokens]")
        v = self.image((image-self.mean2)/self.scale2)
        q = self.language(self.question(question.long()))
        h = self.reason(torch.stack((v, q), 1)[:, None])
        return self.binary(h[:, 0].flatten(1))

    def next_words(self, tokens):
        """Predict word occurrence in the next utterance without generating a prefix."""
        h = self.reason(self.stream.dialogue.encode(tokens))
        return self.future(h.mean(2))

    def save(self, path):
        s = self.stream
        torch.save(dict(format=self.format_id, rules=self.rules, idf=self.idf,
                        unknown=self.unknown, vocabulary=self.vocabulary, vocab=s.vocab,
                        fields=s.fields, values=s.values, d=s.dialogue.slot.size(-1),
                        cutoff=s.cutoff, state=self.state_dict()), path)

    @classmethod
    def load(cls, path):
        data = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        if data.pop("format") != cls.format_id:
            raise ValueError("unknown multimodal checkpoint")
        state = data.pop("state")
        stats = [(state[f"mean{i}"], state[f"scale{i}"]) for i in range(3)]
        rules, words = data.pop("rules"), data.pop("vocabulary")
        idf, unknown = data.pop("idf"), data.pop("unknown")
        stream = Stream(**data, consolidate=True)
        if not torch.equal(stream.dialogue.invalid, state["stream.dialogue.invalid"]):
            raise ValueError("schema does not match the output mask")
        model = cls(stream, idf, unknown, stats, words)
        model.rules = rules
        model.load_state_dict(state, strict=True)
        return model.eval()
