# Tokenizers

*External facts as of 29 December 2026. Model tokenizers change, so check the source before relying on a number.*

## 1. What a tokenizer does

A tokenizer is a pair of functions between strings and integer IDs:

```
encode: str       -> list[int]      "the dog"  -> [id, id, ...]
decode: list[int] -> str            [id, id, ...] -> "the dog"
```

The model only sees the IDs. Each ID is a **token**, and the set of all possible tokens is the **vocabulary**.

The first thing to test is the round trip: `decode(encode(s)) == s`. The reverse, `encode(decode(ids)) == ids`, is not guaranteed, because a model can emit an ID sequence that the encoder would never produce (or bytes that are not valid UTF-8).

## 2. Three quantities to watch

| Quantity | Definition | Why it matters |
|---|---|---|
| **Vocabulary size** `V` | Number of distinct token IDs | The embedding table is `V × d_model`, and the output layer scores all `V` tokens at every step |
| **Compression ratio** | `UTF-8 bytes / number of tokens` | Higher means shorter sequences. Full self-attention cost grows with the square of sequence length |
| **Sparsity** | How unevenly the vocabulary is used | Rarely seen tokens have embeddings that get little training |

These pull against each other. A bigger vocabulary can pack more bytes into one token, but each token is seen less often and costs more parameters. For scale, with `d_model = 4096`, a 200,000-token embedding table alone is about 819 million parameters.

## 3. Two bad baselines: characters and bytes

**Character tokenizer:** one token per Unicode code point, `ID = ord(c)`.

- Huge vocabulary: 1,114,112 possible code points (about 150,000 are assigned)
- Very sparse: most of them almost never appear
- Poor compression: exactly one character per token

Building the vocabulary only from characters seen in training shrinks `V`, but then an unseen character cannot be encoded.

**Byte tokenizer:** one token per UTF-8 byte.

- Tiny vocabulary: 256, and every string can be encoded
- Dense: every ID is a real byte (a few values never occur in valid UTF-8)
- No compression: the ratio is exactly 1, so sequences are as long as they can get. One Hindi character or emoji takes 3 or 4 tokens

So the character tokenizer is bad on vocabulary *and* compression, while the byte tokenizer trades all of its compression for a small vocabulary. (Section 7 covers research that makes raw bytes work by changing the model.)

## 4. BPE: the standard compromise

Byte-pair encoding (BPE) starts from the 256 bytes and repeatedly merges the most frequent neighbouring pair into a new token.

Training text: `low low lower`

1. Start with single bytes: `l o w ␣ l o w ␣ l o w e r`
2. The most frequent pair is `l`+`o` (3 times, tied with `o`+`w`). Merge it into `lo`
3. Now `lo`+`w` is the most frequent. Merge it into `low`
4. The word `lower` is now `low` + `e` + `r`

Frequent strings get one token, and anything unfamiliar falls back to smaller pieces, down to single bytes. You choose `V` by choosing how many merges to learn.

## 5. Code: all three side by side

Save as `toy_tokenizers.py` and run `python3 toy_tokenizers.py`. No dependencies.

```python
from collections import Counter

class ByteTokenizer:
    vocab_size = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        return bytes(ids).decode("utf-8", errors="replace")

class CharTokenizer:
    vocab_size = 0x110000  # every Unicode code point

    def encode(self, text: str) -> list[int]:
        return [ord(c) for c in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(map(chr, ids))

def merge(ids, pair, new_id):
    """Replace every occurrence of `pair` in `ids` with `new_id`."""
    out, i = [], 0
    while i < len(ids):
        if tuple(ids[i:i + 2]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out

class BPETokenizer(ByteTokenizer):
    def __init__(self):
        self.merges = {}  # (id, id) -> new id, in the order learned
        self.vocab = {i: bytes([i]) for i in range(256)}

    @property
    def vocab_size(self):
        return len(self.vocab)

    def train(self, text: str, num_merges: int):
        ids = super().encode(text)
        for new_id in range(256, 256 + num_merges):
            pairs = Counter(zip(ids, ids[1:]))
            if not pairs:
                break
            best = max(pairs, key=pairs.get)  # ties: first one seen
            self.merges[best] = new_id
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]
            ids = merge(ids, best, new_id)

    def encode(self, text: str) -> list[int]:
        ids = super().encode(text)
        for pair, new_id in self.merges.items():  # apply in the order learned
            ids = merge(ids, pair, new_id)
        return ids

    def decode(self, ids: list[int]) -> str:
        data = b"".join(self.vocab[i] for i in ids)
        return data.decode("utf-8", errors="replace")

def report(name, tok, text):
    ids = tok.encode(text)
    assert tok.decode(ids) == text  # round trip
    ratio = len(text.encode("utf-8")) / len(ids)
    used = len(set(ids)) / tok.vocab_size
    print(f"{name:5} vocab={tok.vocab_size:>9,} tokens={len(ids):3} "
          f"bytes/token={ratio:.2f} used={used:.4%}")

train_text = "the cat sat on the mat. the dog sat on the log. " * 20
test_text = "the dog sat on the mat. 🐈"

bpe = BPETokenizer()
bpe.train(train_text, num_merges=20)

report("char", CharTokenizer(), test_text)
report("byte", ByteTokenizer(), test_text)
report("bpe", bpe, test_text)
```

Output:

```
char  vocab=1,114,112 tokens= 25 bytes/token=1.12 used=0.0012%
byte  vocab=      256 tokens= 28 bytes/token=1.00 used=6.2500%
bpe   vocab=      276 tokens= 13 bytes/token=2.15 used=4.3478%
```

Reading the numbers:

- BPE adds only 20 tokens to the byte vocabulary and more than halves the sequence length.
- The test sentence looks like the training text, which flatters BPE.
- `used` is the share of the vocabulary that this one short text touches. To measure sparsity properly, count token frequencies over a large corpus.

**Exercise:** train with `num_merges` of 0, 5, 20 and 500. Compare `"the dog sat on the mat. "` with `"Tokenizers compress unfamiliar words poorly."`. What is `vocab_size` after asking for 500 merges?

<details>
<summary>Answer</summary>

| Merges requested | `vocab_size` | Bytes/token, familiar | Bytes/token, unfamiliar |
|---|---|---|---|
| 0 | 256 | 1.0 | 1.0 |
| 5 | 261 | 1.6 | 1.0 |
| 20 | 276 | 2.67 | 1.0 |
| 500 | 290 | 2.67 | 1.0 |

Training stops at 290 because the repetitive text collapses into a single token, leaving no pairs to merge. None of the merges help the unfamiliar sentence: a BPE vocabulary is only as good as its training data.

</details>

## 6. Real tokenizers

Production tokenizers add rules this toy skips. In particular they pre-split text (spaces, punctuation, digits) to limit what can be merged.

### GPT-5: `o200k_base`

GPT-5's tokenizer *is* BPE: BPE is the method, and `o200k_base` is one vocabulary of about 200,000 tokens built with it. OpenAI's `tiktoken` [maps GPT-5 to it](https://github.com/openai/tiktoken/blob/main/tiktoken/model.py), as for GPT-4o.

```python
# pip install tiktoken
import tiktoken

for name in ["cl100k_base", "o200k_base"]:  # GPT-4, then GPT-5
    enc = tiktoken.get_encoding(name)
    for text in ["strawberry", " strawberry", "1234567", "नमस्ते दुनिया"]:
        ids = enc.encode(text)
        assert enc.decode(ids) == text
        # A single token can be part of a character, which prints as a replacement symbol
        pieces = [enc.decode([i]) for i in ids]
        print(name, repr(text), len(ids), len(text.encode()) / len(ids), pieces)
```

| Text | `cl100k_base` (~100K) | `o200k_base` (~200K) | Bytes/token |
|---|---|---|---|
| `strawberry` | `str·aw·berry` | `st·raw·berry` | 3.3 → 3.3 |
| `" strawberry"` (leading space) | 1 token | 1 token | 11 → 11 |
| `1234567` | `123·456·7` | `123·456·7` | 2.3 → 2.3 |
| `नमस्ते दुनिया` (Hindi, "hello world") | 13 tokens | 5 tokens | 2.8 → 7.4 |

Doubling the vocabulary changed little for these English and digit examples but compressed the Hindi far better.

### Other frontier models

| Model | Method | Vocabulary | Run it locally? |
|---|---|---|---|
| GPT-5 | Byte-level BPE | ~200K | Yes (`tiktoken`) |
| Claude | Not published | Not published | No, use the [token counting API](https://platform.claude.com/docs/en/build-with-claude/token-counting) |
| Gemini | SentencePiece | 262,144 (through Gemini 3, per a [third-party port](https://docs.rs/gemini-tokenizer/latest/gemini_tokenizer/)) | Partly |
| DeepSeek V4 | Byte-level BPE | [129,280](https://huggingface.co/docs/transformers/en/model_doc/deepseek_v4) (config default) | Yes |
| Qwen 3.5 / 4 | Byte-level BPE | 248,320 (per a [community comment](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/82)) | Yes |

Two details worth knowing:

- Claude 4.7 and later [use a newer tokenizer](https://platform.claude.com/docs/en/build-with-claude/token-counting) that produces about 30% more tokens than earlier Claude models for the same text.
- Qwen splits numbers into [one token per digit](https://arxiv.org/pdf/2611.27506).

The same prompt can therefore cost a different number of tokens on different models. Fewer tokens does not by itself mean cheaper or better, since price per token and model quality differ too.

## 7. Tokenizer-free models (mostly research)

These read raw bytes, keeping the tiny vocabulary, and recover compression by grouping bytes *inside* the model.

- [Byte Latent Transformer](https://aclanthology.org/2025.acl-long.453.pdf): splits bytes into variable-sized patches based on how uncertain the next byte is
- [H-Net](https://proceedings.iclr.cc/paper_files/paper/2026/file/f1aa53cac69ef6980ca4a911ffcf278b-Paper-Conference.pdf): learns the grouping during training

## 8. Check yourself

1. Why is a character tokenizer worse than a byte tokenizer on vocabulary size, yet barely better on compression?
2. Is GPT-5's tokenizer an alternative to BPE?
3. Why might a model struggle to count the letters in a word?
4. What goes wrong if you make the vocabulary much larger?

<details>
<summary>Answers</summary>

1. There are over a million code points, but each token still covers only one character, which is about one byte in English.
2. No. It is BPE with a particular vocabulary and splitting rules.
3. It sees multi-letter chunks, not individual letters.
4. The embedding and output layers grow, and more tokens are too rare to be trained well.

</details>
