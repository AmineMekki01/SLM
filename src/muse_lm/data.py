from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from hashlib import blake2b, sha256
from json import dumps, loads
from math import log1p
from pathlib import Path
from re import findall, split
from unicodedata import normalize

import numpy as np
import torch
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer
from torch.utils.data import Dataset

SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>", "<unk>")


def normalize_document(text: str) -> str:
    return normalize("NFKC", text.replace("\x00", "")).strip()


def iter_documents(paths: Iterable[str | Path], text_field: str = "text") -> Iterator[str]:
    for value in paths:
        path = Path(value)
        if path.suffix == ".jsonl":
            with path.open(encoding="utf-8") as source:
                for line_number, line in enumerate(source, 1):
                    if not line.strip():
                        continue
                    record = loads(line)
                    if not isinstance(record.get(text_field), str):
                        raise ValueError(f"{path}:{line_number} has no string field {text_field!r}")
                    text = normalize_document(record[text_field])
                    if text:
                        yield text
        else:
            with path.open(encoding="utf-8") as source:
                for line in source:
                    text = normalize_document(line)
                    if text:
                        yield text


def deduplicate_documents(documents: Iterable[str]) -> Iterator[str]:
    seen = set()
    for document in documents:
        digest = sha256(document.encode()).digest()
        if digest not in seen:
            seen.add(digest)
            yield document


def document_difficulty(text: str) -> float:
    words = findall(r"\b\w+\b", text)
    if not words:
        return float("inf")
    sentences = [part for part in split(r"[.!?]+", text) if part.strip()]
    average_word_length = sum(map(len, words)) / len(words)
    average_sentence_length = len(words) / max(len(sentences), 1)
    return average_word_length + 0.1 * average_sentence_length + 0.05 * log1p(len(words))


def curriculum_documents(documents: Iterable[str], buffer_size: int = 10_000) -> Iterator[str]:
    if buffer_size <= 0:
        raise ValueError("buffer_size must be positive")
    buffer = []
    for document in documents:
        buffer.append(document)
        if len(buffer) == buffer_size:
            yield from sorted(buffer, key=document_difficulty)
            buffer.clear()
    yield from sorted(buffer, key=document_difficulty)


def validation_split(text: str, fraction: float = 0.01, seed: int = 0) -> str:
    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must be between zero and one")
    digest = blake2b(f"{seed}:{text}".encode(), digest_size=8).digest()
    value = int.from_bytes(digest) / 2**64
    return "validation" if value < fraction else "train"


def _word_shingles(text: str, size: int) -> set[tuple[str, ...]]:
    words = findall(r"\w+", normalize_document(text).casefold())
    if not words:
        return set()
    if len(words) <= size:
        return {tuple(words)}
    return {tuple(words[index : index + size]) for index in range(len(words) - size + 1)}


class ContaminationIndex:
    def __init__(self, references: Mapping[str, str], shingle_size: int = 8) -> None:
        if shingle_size <= 0:
            raise ValueError("shingle_size must be positive")
        self.shingle_size = shingle_size
        self.reference_sizes = {}
        self.inverted = {}
        for name, text in references.items():
            shingles = _word_shingles(text, shingle_size)
            if not shingles:
                continue
            self.reference_sizes[name] = len(shingles)
            for shingle in shingles:
                self.inverted.setdefault(shingle, set()).add(name)

    def matches(self, text: str, minimum_coverage: float = 0.5) -> dict[str, float]:
        if not 0.0 < minimum_coverage <= 1.0:
            raise ValueError("minimum_coverage must be in (0, 1]")
        counts = Counter()
        for shingle in _word_shingles(text, self.shingle_size):
            counts.update(self.inverted.get(shingle, ()))
        coverage = {
            name: count / self.reference_sizes[name]
            for name, count in counts.items()
            if count / self.reference_sizes[name] >= minimum_coverage
        }
        return dict(sorted(coverage.items()))


class TextTokenizer:
    def __init__(self, tokenizer: Tokenizer) -> None:
        self.tokenizer = tokenizer

    @classmethod
    def train(cls, documents: Iterable[str], vocab_size: int = 8192) -> "TextTokenizer":
        if vocab_size <= len(SPECIAL_TOKENS) + 256:
            raise ValueError("vocab_size is too small for byte-level coverage")
        tokenizer = Tokenizer(BPE(unk_token="<unk>", byte_fallback=True))
        tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
        tokenizer.decoder = ByteLevelDecoder()
        trainer = BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            special_tokens=list(SPECIAL_TOKENS),
            initial_alphabet=ByteLevel.alphabet(),
            show_progress=False,
        )
        tokenizer.train_from_iterator(documents, trainer)
        return cls(tokenizer)

    @classmethod
    def load(cls, path: str | Path) -> "TextTokenizer":
        return cls(Tokenizer.from_file(str(path)))

    def save(self, path: str | Path) -> None:
        self.tokenizer.save(str(path))

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = self.tokenizer.encode(text).ids
        if add_bos:
            ids.insert(0, self.token_to_id("<bos>"))
        if add_eos:
            ids.append(self.token_to_id("<eos>"))
        return ids

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    def token_to_id(self, token: str) -> int:
        token_id = self.tokenizer.token_to_id(token)
        if token_id is None:
            raise KeyError(token)
        return token_id

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()


def prepare_token_file(
    documents: Iterable[str],
    tokenizer: TextTokenizer,
    output_path: str | Path,
) -> dict[str, int | str]:
    output_path = Path(output_path)
    token_count = 0
    document_count = 0
    with output_path.open("wb") as output:
        for document in documents:
            ids = tokenizer.encode(document, add_eos=True)
            if max(ids, default=0) >= 2**16:
                raise ValueError("uint16 storage requires a vocabulary below 65,536 tokens")
            np.asarray(ids, dtype=np.uint16).tofile(output)
            token_count += len(ids)
            document_count += 1
    metadata = {"dtype": "uint16", "documents": document_count, "tokens": token_count}
    output_path.with_suffix(output_path.suffix + ".json").write_text(dumps(metadata, indent=2) + "\n")
    return metadata


class TokenBlockDataset(Dataset[torch.Tensor]):
    def __init__(self, path: str | Path, sequence_length: int) -> None:
        if sequence_length < 2:
            raise ValueError("sequence_length must be at least two")
        self.tokens = np.memmap(path, mode="r", dtype=np.uint16)
        self.sequence_length = sequence_length

    def __len__(self) -> int:
        return len(self.tokens) // self.sequence_length

    def __getitem__(self, index: int) -> torch.Tensor:
        if not 0 <= index < len(self):
            raise IndexError(index)
        start = index * self.sequence_length
        values = np.array(self.tokens[start : start + self.sequence_length], dtype=np.int64)
        return torch.from_numpy(values)
