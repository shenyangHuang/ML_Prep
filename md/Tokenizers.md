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

## 3. Three bad baselines: characters, bytes and words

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

**Word tokenizer:** one token per word (plus tokens for spaces and punctuation).

- **Good:** each token is a unit with its own meaning, and sequences are short
- **Large vocabulary:** every form (`dog`, `dogs`, `Dog`, names, typos) needs its own ID, and new ones keep appearing
- **Rare words are hard to learn:** word frequencies are long-tailed, so most words occur too seldom to train a good embedding
- **Unseen words break it:** anything outside the training vocabulary becomes `<unk>` at inference. The original text is lost, so the round trip fails, and the model cannot tell one unknown word from another
- **No sharing between related words:** `dog` and `dogs` are unrelated IDs

Capping the vocabulary to control its size only sends more words to `<unk>`.

## 4. BPE: the standard compromise

Byte-pair encoding (BPE) sits between bytes and words. It starts from the 256 bytes and repeatedly merges the most frequent neighbouring pair into a new token. Frequent words end up as one token, rare words split into reusable pieces, and nothing is ever unknown.

### Step 0: pre-tokenize

The text is first cut into chunks (words, numbers, punctuation, spaces), and merges never cross a chunk boundary. A space usually stays attached to the front of the word after it, so `low` and `␣low` are different strings.

```
"low low lower"  ->  "low", "␣low", "␣lower"
```

### Training: learn the merges

1. Start with each chunk as a list of bytes, and count how often each distinct chunk occurs
2. Count every neighbouring pair, weighted by chunk count
3. Merge the most frequent pair into a new token, and record the merge
4. Repeat from step 2 until the vocabulary reaches the target size

On `low low lower`:

| Merge | Pair | Count | Result |
|---|---|---|---|
| 1 | `l` + `o` | 3 (tied with `o` + `w`) | `lo` |
| 2 | `lo` + `w` | 3 | `low` |
| 3 | `␣` + `low` | 2 | `␣low` |

The output is an **ordered list of merges** and a **vocabulary** (ID to bytes). You choose `V` by choosing the number of merges: `V = 256 + merges + special tokens`.

### Encoding: replay the merges

Pre-tokenize the new text the same way, then in each chunk repeatedly apply the pair that was **learned earliest**, until no learned pair is left. Nothing is counted at this stage: the frequencies of the new text do not matter.

With the first two merges, `lower` encodes as `low·e·r`, and `␣slow` as `␣·s·low`.

### Decoding

Look up each ID's bytes, concatenate them, then decode as UTF-8. No merge rules are needed. A single token can hold only part of a character, so decode the whole sequence at once, not token by token.

### Special tokens

Markers such as end-of-text are added to the vocabulary by hand, not learned from merges. Real libraries are careful here: text typed by a user should not silently turn into a control token.

### Strengths and weaknesses

- **Strengths:** you choose the vocabulary size, common text compresses well, and any string can be encoded
- **Weaknesses:** tokens need not match meaningful units, the model cannot directly see the letters inside a token, and languages that were rare in training get poor compression

## 5. Code: all four side by side

Save as `toy_tokenizers.py` and run `python3 toy_tokenizers.py`. No dependencies.

```python
import re
from collections import Counter

# Pre-tokenization: merges never cross these chunk boundaries
# (a simplified, standard-library version of the GPT-2 pattern)
SPLIT = re.compile(r" ?[^\W\d_]+| ?\d{1,3}| ?(?:[^\w\s]|_)+|\s+")
END = "<|end|>"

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

class WordTokenizer:
    """One token per word, space run or punctuation mark seen in training."""
    pattern = re.compile(r"\w+|\s+|[^\w\s]")

    def __init__(self, train_text: str):
        words = sorted(set(self.pattern.findall(train_text)))
        self.itos = ["<unk>"] + words
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.vocab_size = len(self.itos)

    def encode(self, text: str) -> list[int]:
        return [self.stoi.get(w, 0) for w in self.pattern.findall(text)]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)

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

class BPETokenizer:
    def __init__(self):
        self.merges = {}  # (id, id) -> new id; a lower id was learned earlier
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.end_id = None

    @property
    def vocab_size(self):
        return len(self.vocab)

    def train(self, text: str, num_merges: int):
        # Count each distinct chunk once, weighted by how often it occurs
        chunks = Counter(SPLIT.findall(text))
        words = {tuple(c.encode("utf-8")): n for c, n in chunks.items()}
        for new_id in range(256, 256 + num_merges):
            pairs = Counter()
            for ids, n in words.items():
                for pair in zip(ids, ids[1:]):
                    pairs[pair] += n
            if not pairs:
                break
            best = max(pairs, key=pairs.get)  # ties: first one seen
            self.merges[best] = new_id
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]
            words = {tuple(merge(ids, best, new_id)): n for ids, n in words.items()}
        # Special token: added by hand, never produced by merging
        self.end_id = len(self.vocab)
        self.vocab[self.end_id] = END.encode()

    def _encode_chunk(self, chunk: str) -> list[int]:
        ids = list(chunk.encode("utf-8"))
        while len(ids) > 1:
            # Of the pairs present, apply the one learned earliest
            pair = min(zip(ids, ids[1:]),
                       key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])
        return ids

    def encode(self, text: str) -> list[int]:
        ids = []
        for i, part in enumerate(text.split(END)):
            if i > 0:
                ids.append(self.end_id)
            for chunk in SPLIT.findall(part):
                ids += self._encode_chunk(chunk)
        return ids

    def decode(self, ids: list[int]) -> str:
        data = b"".join(self.vocab[i] for i in ids)
        return data.decode("utf-8", errors="replace")

def report(name, tok, text):
    ids = tok.encode(text)
    ratio = len(text.encode("utf-8")) / len(ids)
    print(f"{name:5} vocab={tok.vocab_size:>9,} tokens={len(ids):3} "
          f"bytes/token={ratio:.2f} round_trip={tok.decode(ids) == text}")

train_text = "the cat sat on the mat. the dog sat on the log. " * 20
seen = "the dog sat on the mat."
unseen = "the dogs sat on the mats. 🐈"

bpe = BPETokenizer()
bpe.train(train_text, num_merges=20)
tokenizers = {"char": CharTokenizer(), "byte": ByteTokenizer(),
              "word": WordTokenizer(train_text), "bpe": bpe}

for text in [seen, unseen]:
    print(repr(text))
    for name, tok in tokenizers.items():
        report(name, tok, text)

word = tokenizers["word"]
print(word.decode(word.encode(unseen)))
print([bpe.vocab[i].decode("utf-8", errors="replace") for i in bpe.encode("the dogs" + END)])
```

Output:

```
'the dog sat on the mat.'
char  vocab=1,114,112 tokens= 23 bytes/token=1.00 round_trip=True
byte  vocab=      256 tokens= 23 bytes/token=1.00 round_trip=True
word  vocab=       10 tokens= 12 bytes/token=1.92 round_trip=True
bpe   vocab=      274 tokens=  7 bytes/token=3.29 round_trip=True
'the dogs sat on the mats. 🐈'
char  vocab=1,114,112 tokens= 27 bytes/token=1.11 round_trip=True
byte  vocab=      256 tokens= 30 bytes/token=1.00 round_trip=True
word  vocab=       10 tokens= 14 bytes/token=2.14 round_trip=False
bpe   vocab=      274 tokens= 14 bytes/token=2.14 round_trip=True
the <unk> sat on the <unk>. <unk>
['the', ' dog', 's', '<|end|>']
```

Reading the output:

- On familiar text BPE gives the shortest sequence: 7 tokens against 23 bytes.
- The word tokenizer loses `dogs`, `mats` and the cat. BPE keeps them by falling back to smaller pieces: `dogs` is `␣dog` + `s`.
- The word vocabulary is tiny only because the training text is tiny. On real text it keeps growing.
- The familiar sentence is straight from the training text, which flatters both word and BPE tokenizers.

**Exercise:** train BPE with `num_merges` of 0, 5, 20 and 500. Compare `"the dog sat on the mat."` with `"Tokenizers compress unfamiliar words poorly."`. What is `vocab_size` after asking for 500 merges?

<details>
<summary>Answer</summary>

| Merges requested | `vocab_size` | Bytes/token, familiar | Bytes/token, unfamiliar |
|---|---|---|---|
| 0 | 257 | 1.0 | 1.0 |
| 5 | 262 | 1.53 | 1.0 |
| 20 | 274 | 3.29 | 1.02 |
| 500 | 274 | 3.29 | 1.02 |

Training stops after 17 merges, when every chunk is a single token and no pairs are left (256 bytes + 17 + 1 special token). The merges barely help the unfamiliar sentence: a BPE vocabulary is only as good as its training data.

</details>

## 6. Real tokenizers

Production tokenizers follow the same steps with far more training data, more detailed pre-splitting rules and much faster implementations.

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
5. Why does BPE never need `<unk>`, while a word tokenizer does?
6. When encoding new text, in what order are BPE merges applied?

<details>
<summary>Answers</summary>

1. There are over a million code points, but each token still covers only one character, which is about one byte in English.
2. No. It is BPE with a particular vocabulary and splitting rules.
3. It sees multi-letter chunks, not individual letters.
4. The embedding and output layers grow, and more tokens are too rare to be trained well.
5. BPE's vocabulary includes all 256 bytes, so any string can be written with them. A word vocabulary only covers words seen in training.
6. In the order they were learned, regardless of how frequent the pairs are in the new text.

</details>
