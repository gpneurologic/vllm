#!/usr/bin/env python3
"""Frequency-ranked token list for a reduced DSpark draft vocabulary (fix 2).

The draft head (DSpark) scores all 129,280 tokens for its one guess per step; scoring only the
N tokens the model writes most often makes its LM head and Markov bias ~V/N times cheaper. A
token outside the list can never be guessed (the target model still checks every guess, so
output quality does not change; only acceptance can drop).

Counts tokens of text like what the model writes (code, Markdown, English prose, model answers)
with the model's own tokenizer, ranks them by count (ties and unseen tokens by id, i.e. BPE
merge order), puts every added/special token first, and writes the ranked ids, one per line.
Prints the coverage of the top N on held-out text.

usage: ds41_draft_vocab.py <tokenizer.json> <out.txt> [--base DIR] [--answers GLOB]
         [--held-out 0.1] [--max-mb 200] [--ascii-first]
--base: folder holding the source trees (default ~/src; SOURCES below names them under it).
--ascii-first: after the added tokens, every token that decodes to pure ASCII (English, code),
  then the non-ASCII tokens the corpus saw, then the rest; prints the N that covers those. A
  frequency cut alone (2026-12-06: N 32768) missed 2-5% of the model's own English prose and
  reasoning (topic words like " RSA", " cipher" rank low in a code-heavy corpus), which cost
  about as much draft acceptance as the smaller head saved. Production uses --ascii-first with
  N = added + ASCII + seen non-ASCII (74275 with this tokenizer and corpus).
"""
import argparse
import glob
import json
import os
import random
import sys
from collections import Counter

from tokenizers import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("tokenizer")
ap.add_argument("out")
ap.add_argument("--held-out", type=float, default=0.1)
ap.add_argument("--max-file-kb", type=int, default=400)
ap.add_argument("--max-mb", type=float, default=200, help="cap on text read per source")
ap.add_argument("--base", default=os.path.expanduser("~/src"))
ap.add_argument("--answers", default=os.path.expanduser("~/bench/streamexp/results/gsm_*.json"))
ap.add_argument("--ascii-first", action="store_true")
a = ap.parse_args()

B = a.base
SKIP_DIRS = {"node_modules", "target", ".git", "dist", "build", "__pycache__", ".venv", "venv",
             "site-packages", "vendor", ".mypy_cache", ".pytest_cache", "third_party"}
CODE = (".py", ".ts", ".tsx", ".js", ".mjs", ".rs", ".c", ".cc", ".cpp", ".h", ".hpp", ".sh",
        ".toml", ".yaml", ".yml", ".json", ".html", ".css", ".go", ".java", ".sql", ".jinja")
PROSE = (".md", ".rst", ".txt")
# (name, roots, extensions, weight): weight = how many times its counts are added
SOURCES = [
    ("code", [f"{B}/server-webui", f"{B}/search-bridge", f"{B}/searxng", f"{B}/vllm",
              f"{B}/csrc", f"{B}/bench", f"{B}/llm"], CODE, 1),
    ("prose", [B], PROSE, 3),
]


def files(roots, exts):
    for r in roots:
        for d, dirs, fs in os.walk(r):
            dirs[:] = [x for x in dirs if x not in SKIP_DIRS and not x.startswith(".")]
            for f in fs:
                if f.endswith(exts):
                    p = os.path.join(d, f)
                    try:
                        if os.path.getsize(p) <= a.max_file_kb * 1024:
                            yield p
                    except OSError:
                        pass


tok = Tokenizer.from_file(a.tokenizer)
V = tok.get_vocab_size(with_added_tokens=True)
rng = random.Random(0)
train, held = Counter(), {}
for name, roots, exts, wt in SOURCES:
    texts, total = [], 0
    for p in files(roots, exts):
        try:
            t = open(p, encoding="utf-8").read()
        except (UnicodeDecodeError, OSError):
            continue
        texts.append(t)
        total += len(t)
        if total > a.max_mb * 1e6:
            break
    rng.shuffle(texts)
    cut = int(len(texts) * a.held_out)
    hc = Counter()
    for i, enc in enumerate(tok.encode_batch(texts, add_special_tokens=False)):
        (hc if i < cut else train).update({k: v * (1 if i < cut else wt) for k, v in Counter(enc.ids).items()})
    held[name] = hc
    print(f"{name}: {len(texts)} files, {total / 1e6:.1f} MB", flush=True)

# model answers (GSM8K runs): held out half, counted half
ans = []
for f in glob.glob(a.answers):
    ans += [it.get("text") or "" for it in json.load(open(f))["items"]]
rng.shuffle(ans)
hc = Counter()
for i, enc in enumerate(tok.encode_batch(ans, add_special_tokens=False)):
    (hc if i % 2 else train).update({k: v * (1 if i % 2 else 3) for k, v in Counter(enc.ids).items()})
held["answers"] = hc
print(f"answers: {len(ans)} model outputs", flush=True)

special = sorted({t.id if hasattr(t, "id") else i for i, t in tok.get_added_tokens_decoder().items()})
sp = set(special)
rank = sorted(range(V), key=lambda i: (-train.get(i, 0), i))
order = special + [i for i in rank if i not in sp]
if a.ascii_first:
    def is_ascii(i):
        s = tok.decode([i], skip_special_tokens=False)
        return bool(s) and s.isascii() and "�" not in s

    asc = [i for i in order if i not in sp and is_ascii(i)]
    aset = set(asc)
    seen_other = [i for i in order if i not in sp and i not in aset and train.get(i, 0)]
    oset = set(seen_other)
    order = special + asc + seen_other + [i for i in order if i not in sp and i not in aset
                                          and i not in oset]
    print(f"--ascii-first: {len(special)} added + {len(asc)} ASCII + {len(seen_other)} seen "
          f"non-ASCII = N {len(special) + len(asc) + len(seen_other)}")
with open(a.out, "w") as f:
    f.write("\n".join(map(str, order)) + "\n")
print(f"vocab {V}, {len(special)} added tokens first, {sum(1 for v in train.values() if v)} seen; "
      f"wrote {a.out}")
for n in (16384, 24576, 32768, 49152, 65536, 74275):
    top = set(order[:n])
    cov = ", ".join(f"{k} {100 * sum(v for i, v in c.items() if i in top) / max(sum(c.values()), 1):.2f}%"
                    for k, c in held.items())
    print(f"top {n}: held-out coverage {cov}")
