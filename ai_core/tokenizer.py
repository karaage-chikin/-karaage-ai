"""A tiny corpus-built character tokenizer; no pretrained vocabulary."""
from collections import Counter


class CharacterTokenizer:
    def __init__(self, characters):
        ordered = sorted(set(characters))
        self.itos = ["<unk>"] + ordered
        self.stoi = {token: index for index, token in enumerate(self.itos)}
        self.unk_id = 0

    @classmethod
    def train(cls, text: str):
        if not text:
            raise ValueError("Training text is empty")
        return cls(Counter(text).keys())

    @property
    def vocab_size(self):
        return len(self.itos)

    def encode(self, text: str):
        return [self.stoi.get(char, self.unk_id) for char in text]

    def decode(self, token_ids):
        return "".join(self.itos[int(index)] if 0 <= int(index) < len(self.itos) else "�"
                       for index in token_ids if int(index) != self.unk_id)

    def to_dict(self):
        return {"itos": self.itos}

    @classmethod
    def from_dict(cls, data):
        tokenizer = cls(data["itos"][1:])
        tokenizer.itos = list(data["itos"])
        tokenizer.stoi = {token: index for index, token in enumerate(tokenizer.itos)}
        return tokenizer
