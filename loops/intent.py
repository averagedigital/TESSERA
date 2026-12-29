"""Selective updates of a shared GRID command from English requests."""
import re
from zlib import crc32

import torch
from torch import nn

from loops.alpha import SpokenAlpha, SpokenConversation


class IntentAlpha(SpokenAlpha):
    format_id = "tessera-alpha-intent-1"

    def __init__(self, stream, idf, unknown, stats, vocabulary):
        super().__init__(stream, idf, unknown, stats, vocabulary)
        self.listener = nn.Sequential(nn.Conv1d(128, 192, 3, padding=1), nn.GELU(),
                                      nn.AdaptiveMaxPool1d(1), nn.Flatten(), nn.LayerNorm(192))
        self.route = nn.Linear(320, 3)
        self.digits = nn.Linear(192, 10)
        self.intent = nn.Linear(2048, 1)
        self.sentence = nn.Sequential(nn.Linear(27, 20), nn.Unflatten(1, (4, 5)))
        self.register_buffer("threshold", torch.ones(()))
        self.to(self.grid.pos)

    def classify(self, features):
        h = self.listener(features)
        return self.route(torch.cat((h, self.detector[:4](features)), 1)), self.digits(h)

    def text_features(self, texts):
        rows = self.grid.pos.new_zeros(len(texts), 2048)
        for i, text in enumerate(texts):
            for word in re.findall("[a-z]+", text.lower()):
                rows[i, crc32(word.encode()) % 2048] = 1
        return rows

    def subjects(self, names):
        ids = torch.tensor([ord(w[-1]) - 96 for w in names], device=self.grid.pos.device)
        return torch.nn.functional.one_hot(ids, 27).to(self.grid.pos)

    def start(self):
        return IntentConversation(self)


class IntentConversation(SpokenConversation):
    def _write(self, proposal, expected):
        m = self.model
        index = m.address(proposal).argmax(-1).item()
        if m.fields[index] != expected:
            return False
        updated = self.facts.clone()
        updated[:, index] = proposal
        self.facts = updated
        return m.fields[index]

    @torch.no_grad()
    def listen(self, pcm):
        if self.facts is None:
            raise ValueError("observe a clip first")
        m = self.model
        x = m.request_features(pcm)[None]
        route, digits = m.classify(x)
        confidence, action = route.softmax(1).max(1)
        if not action.item() or confidence < m.threshold:
            return False
        if action.item() == 1:
            return self._write(m.request_state(x), "colour")
        bank, _ = m.encode_word(m.characters(m.words[4]))
        return self._write(digits.softmax(1) @ bank, "digit")

    @torch.no_grad()
    def update(self, text):
        if self.facts is None:
            raise ValueError("observe a clip first")
        m = self.model
        text = text.replace("’", "'")
        if not text.isascii() or any(c.isdigit() for c in text):
            return False
        words = re.findall(r"[a-z']+", text.lower())
        values = [w for w in words if w in m.words[1] or w in m.words[4]]
        if (len(values) != 1 or "?" in text or any(w.endswith("n't") for w in words)
                or set(words) & {"not", "no", "never", "without", "except", "avoid", "from",
                                 "remove", "or", "and", "instead", "neither"}):
            return False
        if text.strip().lower() != values[0] and m.intent(m.text_features([text])).item() < 0:
            return False
        proposal, _ = m.encode_word(m.characters(values))
        return self._write(proposal, "colour" if values[0] in m.words[1] else "digit")

    @torch.no_grad()
    def reply(self, field="colour"):
        value = self.ask(field)
        symbols = ("The", field, "is", "are", value)
        plan = self.model.sentence(self.model.subjects([field])).argmax(-1)[0].tolist()
        return " ".join(symbols[i] for i in plan) + "."
