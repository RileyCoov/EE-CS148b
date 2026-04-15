from collections import Counter
import regex as re

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

def merge_pair(seq, pair, merged_tok):
    out = []
    i = 0
    while i < len(seq):
        if i + 1 < len(seq) and seq[i] == pair[0] and seq[i+1] == pair[1]:
            out.append(merged_tok)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return tuple(out)


def train_bpe(input_path, vocab_size, special_tokens):
    #Return vocab dict(int, bytes), merges list[tuple[bytes,bytes]]
    vocab = {i: bytes([i]) for i in range(256)}
    next_id = 256

    for token in special_tokens:
        b = token.encode("utf-8")
        if b not in vocab.values():
            vocab[next_id] = b
            next_id += 1

    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()

    chunks = [text]
    if special_tokens:
        pattern = "|".join(re.escape(tok) for tok in special_tokens)
        chunks = re.split(pattern, text)

    pretok_counts = Counter()
    for chunk in chunks:
        for m in re.finditer(PAT, chunk):
            s = m.group(0)
            pretok_counts[s.encode("utf-8")] += 1

    tokenized = {}
    for pretok, count in pretok_counts.items():
        tokenized[tuple(bytes([b]) for b in pretok)] = count

    #Now into the actual bpe work
    merges = []

    while len(vocab) < vocab_size:
        pair_counts = Counter()

        for seq, freq in tokenized.items():
            for i in range(len(seq) - 1):
                pair_counts[(seq[i], seq[i+1])] += freq

        if not pair_counts:
            break

        max_freq = max(pair_counts.values())
        best_pair = max(pair for pair, c in pair_counts.items() if c == max_freq)

        merged_tok = best_pair[0] + best_pair[1]
        merges.append(best_pair)
        vocab[next_id] = merged_tok
        next_id += 1

        new_tokenized = {}
        for seq, freq in tokenized.items():
            new_seq = merge_pair(seq, best_pair, merged_tok)
            new_tokenized[new_seq] = new_tokenized.get(new_seq, 0) + freq

        tokenized = new_tokenized

    return vocab, merges

def save_vocab(vocab, filename="vocab.txt"):
    with open(filename, "w", encoding="utf-8") as f:
        for token_id, token_bytes in vocab.items():
            f.write(f"{token_id}\t{repr(token_bytes)}\n")


def save_merges(merges, filename="merges.txt"):
    with open(filename, "w", encoding="utf-8") as f:
        for left, right in merges:
            f.write(f"{repr(left)}\t{repr(right)}\n")


def train_bpw_tinystories():
    input_path = "/Users/Riley/Desktop/148DL/hw1/data/TinyStoriesV2-GPT4-train.txt"
    special_tokens = ["<|endoftext|>"]
    vocab_size = 10000
    vocab, merges = train_bpe(input_path, vocab_size, special_tokens)
    return vocab, merges

if __name__ == "__main__":
    vocab, merges = train_bpw_tinystories()
    save_vocab(vocab, "tinystories_vocab.txt")
    save_merges(merges, "tinystories_merges.txt")
    print("Saved vocab to tinystories_vocab.txt")
    print("Saved merges to tinystories_merges.txt")
