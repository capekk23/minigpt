"""Fast Rust-backed Byte-Level BPE tokenizer wrapper (HuggingFace tokenizers)."""

from pathlib import Path
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


class FastBPETokenizer:
    def __init__(self, tok: Tokenizer):
        self._tok = tok

    @classmethod
    def natrenuj_ze_souboru(cls, soubory, velikost_slovniku=16384):
        tok = Tokenizer(models.BPE(unk_token='<UNK>'))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=velikost_slovniku,
            min_frequency=2,
            special_tokens=['<UNK>', '<BOS>', '<EOS>'],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        tok.train([str(Path(f)) for f in soubory], trainer)
        return cls(tok)

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text).ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [e.ids for e in self._tok.encode_batch(texts)]

    def decode(self, ids: list[int]) -> str:
        return self._tok.decode(ids, skip_special_tokens=True)

    def velikost(self) -> int:
        return self._tok.get_vocab_size()

    def eos_id(self) -> int:
        return self._tok.token_to_id('<EOS>') or 0

    def uloz(self, cesta):
        Path(cesta).parent.mkdir(parents=True, exist_ok=True)
        self._tok.save(str(cesta))

    @classmethod
    def nacti(cls, cesta):
        return cls(Tokenizer.from_file(str(cesta)))
