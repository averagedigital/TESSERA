"""One shared Situation for audiovisual commands, text updates and dialogue."""
import re

import torch
from torch import nn

from baseline.value_ranker import ValueRanker
from loops.grid_speech import GridCodec
from loops.multimodal import Multimodal


class Alpha(Multimodal):
    """A fixed-schema reader. Session state is separate from the model weights."""

    format_id = "tessera-alpha-1"
    fields = ("command", "colour", "preposition", "letter", "digit", "adverb")
    words = (("bin", "lay", "place", "set"), ("blue", "green", "red", "white"),
             ("at", "by", "in", "with"), tuple("abcdefghijklmnopqrstuvxyz"),
             ("eight", "five", "four", "nine", "one", "seven", "six", "three", "two", "zero"),
             ("again", "now", "please", "soon"))

    def __init__(self, stream, idf, unknown, stats, vocabulary):
        super().__init__(stream, idf, unknown, stats, vocabulary)
        d = stream.dialogue.slot.size(-1)
        self.grid = GridCodec()
        self.up = nn.Linear(128, d)
        self.down = nn.Linear(d, 128)
        self.spelling = nn.Sequential(nn.Embedding(27, 24, padding_idx=0),
                                      nn.Flatten(), nn.Linear(144, 256), nn.LayerNorm(256))
        self.address = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 6))
        self.ranker = ValueRanker(stream)
        self.to(stream.dialogue.slot)

    def _project(self, slots):
        return self.down(self.reason(self.up(slots))).flatten(2)

    def encode_clip(self, video, audio):
        if (video.ndim != 5 or audio.ndim != 3 or video.shape[:2] != audio.shape[:2]
                or audio.size(1) != 12):
            raise ValueError("expected twelve synchronized chunks")
        slots = self.grid._slots(video.flatten(0, 1), audio.flatten(0, 1))
        history = self._project(slots.unflatten(0, (-1, 12)) + self.grid.pos)
        return self.grid.pool(history).transpose(1, 2).softmax(-1) @ history

    def encode_voice(self, audio):
        """Read the colour vector directly from a spoken GRID command."""
        if audio.ndim != 3 or audio.shape[1:] != (12, 3528):
            raise ValueError("expected twelve PCM chunks")
        sound = self.grid.encode_pcm(audio.flatten(0, 1)).reshape(-1, 12, 128)
        slots = torch.stack((torch.zeros_like(sound), sound), 2)
        history = self._project(slots + self.grid.pos)
        return (self.grid.pool(history)[:, :, 1].softmax(1).unsqueeze(1) @ history)[:, 0]

    def characters(self, words):
        if not words or isinstance(words, str):
            raise ValueError("expected a batch of GRID words")
        rows = []
        for word in words:
            if not isinstance(word, str) or not any(word.lower() in group for group in self.words):
                raise ValueError("expected one GRID word")
            rows.append([ord(c) - 96 for c in word.lower()] + [0] * (6 - len(word)))
        return torch.tensor(rows, device=self.grid.pos.device)

    def encode_word(self, characters):
        if (characters.ndim != 2 or characters.size(1) != 6 or not len(characters)
                or characters.dtype not in (torch.int32, torch.int64)
                or characters.min() < 0 or characters.max() > 26):
            raise ValueError("expected [batch, 6] letter IDs in 0..26")
        slots = self.spelling(characters).reshape(-1, 1, 2, 128)
        proposal = self._project(slots)[:, 0]
        return proposal, self.address(proposal)

    def read_command(self, facts):
        return self.grid._words(facts)

    def start(self):
        return Conversation(self)


class Conversation:
    def __init__(self, model):
        self.model = model
        self.dialogue = model.session(ranker=model.ranker)
        self.facts = None

    @torch.no_grad()
    def clip(self, video, audio):
        if video.size(0) != 1:
            raise ValueError("expected a single clip")
        self.facts = self.model.encode_clip(video, audio)

    @torch.no_grad()
    def correct(self, word):
        if self.facts is None:
            raise ValueError("observe a clip first")
        proposal, address = self.model.encode_word(self.model.characters([word]))
        updated = self.facts.clone()
        updated[:, address.argmax(-1).item()] = proposal
        self.facts = updated

    @torch.no_grad()
    def voice(self, audio):
        if self.facts is None:
            raise ValueError("observe a clip first")
        if audio.shape != (1, 12, 3528) or not audio.any():
            raise ValueError("expected one non-silent GRID utterance")
        self._colour(self.model.encode_voice(audio))

    def _colour(self, proposal):
        updated = self.facts.clone()
        updated[:, 1] = proposal
        self.facts = updated

    @torch.no_grad()
    def update(self, text):
        """Accept explicit, positive instructions for the observed colour."""
        if self.facts is None:
            raise ValueError("observe a clip first")
        match = re.fullmatch(
            r"(?:please )?(?:(?:change|set) (?:it|the colou?r|the lights?) to |"
            r"make (?:it|the lights?) |(?:it|the colou?r) is )?([a-z]+)(?: please)?[.!]?",
            " ".join(text.lower().split()))
        if not match or match[1] not in self.model.words[1]:
            raise ValueError("expected an explicit colour update such as 'make it green'")
        proposal, _ = self.model.encode_word(self.model.characters([match[1]]))
        self._colour(proposal)

    def reply(self):
        return f"The colour is {self.ask('colour')}."

    @torch.no_grad()
    def ask(self, field=None):
        if self.facts is None:
            raise ValueError("observe a clip first")
        ids = self.model.read_command(self.facts).argmax(-1)[0].tolist()
        words = [group[i] for group, i in zip(self.model.words, ids, strict=True)]
        return " ".join(words) if field is None else words[self.model.fields.index(field)]

    def turn(self, user, previous=""):
        reading = self.dialogue.append("user", user, previous=previous)
        ids = reading.logits.argmax(-1)[0].tolist()
        stream = self.model.stream
        return {" ".join(key): next(w for w, index in book.items() if index == i)
                for key, book, i in zip(stream.fields, stream.values, ids, strict=True) if i}

    def clear_buffer(self):
        """Discard dialogue episodes and raw text while keeping the two latent states."""
        state = self.dialogue.state
        self.dialogue = self.model.session(ranker=self.model.ranker)
        self.dialogue.state = state


class SpokenAlpha(Alpha):
    """Variable-duration colour requests with a shared acoustic front end."""

    format_id = "tessera-alpha-spoken-1"

    def __init__(self, stream, idf, unknown, stats, vocabulary):
        super().__init__(stream, idf, unknown, stats, vocabulary)
        self.detector = nn.Sequential(nn.Conv1d(128, 128, 5, padding=2), nn.GELU(),
                                      nn.AdaptiveMaxPool1d(1), nn.Flatten(),
                                      nn.Linear(128, 256), nn.LayerNorm(256)).to(self.grid.pos)

    def request_features(self, pcm):
        if (pcm.ndim != 1 or pcm.dtype != torch.int16 or not 3528 <= len(pcm) <= 147000
                or not pcm.any()):
            raise ValueError("expected 0.24 to 10 seconds of non-silent mono int16 at 14700 Hz")
        padded = torch.nn.functional.pad(pcm, (0, -len(pcm) % 882))
        return self.grid.encode_pcm(padded.unfold(0, 3528, 882)).T

    def request_state(self, features):
        slots = self.detector(features).reshape(-1, 1, 2, 128)
        return self._project(slots)[:, 0]

    def encode_request(self, pcm):
        return self.request_state(self.request_features(pcm)[None])

    def start(self):
        return SpokenConversation(self)


class SpokenConversation(Conversation):
    @torch.no_grad()
    def listen(self, pcm):
        if self.facts is None:
            raise ValueError("observe a clip first")
        self._colour(self.model.encode_request(pcm))
