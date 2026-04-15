import ast
from typing import Iterable, Iterator
from tqdm import tqdm

import random
import regex as re
from eecs148b_hw1.bpe import merge_pair
from eecs148b_hw1.bpe import train_bpe

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


class Tokenizer:
    def __init__(self, vocab, merges, special_tokens=None):
        """
        vocab: dict[int, bytes]
        merges: list[tuple[bytes, bytes]]
        special_tokens: list[str] | None
        """
        self.vocab = dict(vocab)
        self.merges = list(merges)
        self.special_tokens = list(special_tokens) if special_tokens is not None else []

        next_id = max(self.vocab.keys()) + 1 if self.vocab else 0
        existing_values = set(self.vocab.values())
        for tok in self.special_tokens:
            tok_bytes = tok.encode("utf-8")
            if tok_bytes not in existing_values:
                self.vocab[next_id] = tok_bytes
                existing_values.add(tok_bytes)
                next_id += 1

        self.bytes_to_id = {bytes: id for id, bytes in self.vocab.items()}
        self.special_token_to_id = {special_token: self.bytes_to_id[special_token.encode("utf-8")] for special_token in self.special_tokens}



    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        vocab = {}
        with open(vocab_filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line:
                    continue

                token_id_str, token_bytes_r = line.split("\t", 1)
                token_id = int(token_id_str)
                token_bytes = ast.literal_eval(token_bytes_r)
                vocab[token_id] = token_bytes

        merges = []
        with open(merges_filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line:
                    continue
                left_repr, right_repr = line.split("\t", 1)
                left = ast.literal_eval(left_repr)
                right = ast.literal_eval(right_repr)
                merges.append((left, right))

        return cls(vocab, merges, special_tokens=special_tokens)
    

    def _encode_pretoken(self, pretok):
        token_bytes = pretok.encode("utf-8")
        seq = [bytes([b]) for b in token_bytes]

        for pair in self.merges:
            merged_tok = pair[0] + pair[1]
            seq = merge_pair(seq, pair, merged_tok)

        return [self.bytes_to_id[tok] for tok in seq]
    
    def encode(self, text):
        ids = []

        if self.special_tokens:
            specials = sorted(self.special_tokens, key=len, reverse=True)
            pattern = "(" + "|".join(re.escape(tok) for tok in specials) + ")"
            parts = re.split(pattern, text)
        else:
            parts = [text]

        for part in tqdm(parts, desc="Encoding parts"):
            if part == "":
                continue

            if part in self.special_token_to_id:
                ids.append(self.special_token_to_id[part])
                continue

            for m in re.finditer(PAT, part):
                pretok = m.group(0)
                ids.extend(self._encode_pretoken(pretok))

        return ids
    
    def encode_iterable(self, iterable):
        for chunk in iterable:
            for token_id in self.encode(chunk):
                yield token_id

    def decode(self, ids):
        pieces = []
        for token_id in ids:
            if token_id not in self.vocab:
                raise ValueError(f"Unknown token id: {token_id}")
            pieces.append(self.vocab[token_id])

        all_bytes = b"".join(pieces)
        return all_bytes.decode("utf-8", errors="replace")



if __name__ == "__main__":
    input_path = "/Users/Riley/Desktop/148DL/hw1/data/TinyStoriesV2-GPT4-train.txt"
    special_tokens = ["<|endoftext|>"]
    vocab_size = 10000

    vocab, merges = train_bpe(input_path, vocab_size, special_tokens)
    tokenizer = Tokenizer(vocab, merges, special_tokens)

    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()

    docs = [doc for doc in text.split("<|endoftext|>") if doc.strip()]

    sampled_docs = random.sample(docs, 10)

    total_bytes = sum(len(doc.encode("utf-8")) for doc in sampled_docs)
    total_tokens = sum(len(tokenizer.encode(doc)) for doc in sampled_docs)

    compression_ratio = total_bytes / total_tokens

    print("num sampled docs:", len(sampled_docs))
    print("total bytes:", total_bytes)
    print("total tokens:", total_tokens)
    print("compression ratio (bytes/token):", compression_ratio)