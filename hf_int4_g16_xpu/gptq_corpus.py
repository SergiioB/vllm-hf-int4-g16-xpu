"""Calibration and evaluation corpus for ``quantize_gptq.py``, for any tokenizer.

Written for the Exp 19 recipe; the token ids depend on the tokenizer, so KL numbers compare only
inside one model family.
  eval: 4 x 512 tokens of WikiText-2 test, 4 x 512 tokens of difflib.py + inspect.py + argparse.py
  cal:  256 x 512 WikiText-2 train prose rows (strided) interleaved with 256 x 512 Python-stdlib code
        rows (files in seed-101 shuffled order, at most 2 chunks per file)
  every calibration row has zero 6-gram overlap with both eval sets (checked; a ValueError, never an assert)

Chat eval (``--chat-prompts``): a second, standalone file for the ``ood_chat`` KL domain of ``quantize_gptq.py
--chat-eval``.  It leaves the pinned corpus untouched (its digests stay valid).  Rows are 512 tokens of
chat-templated conversations; each row starts at a conversation boundary, so the template's own start token sits at
position 0.  A row that shares a 6-gram with the corpus's calibration rows is an error.  The prompts file is jsonl,
one conversation per line: ``{"messages": [{"role", "content"}, ...]}`` or ``{"prompt": str, "response": str}``
(``response`` optional).

The code rows come from the interpreter's own standard library, so build the corpus with the same
Python version every time (the pinned image has Python 3.12.3).  ``meta`` records the version and
the SHA-256 of every row set.  WikiText-2 comes from the ``Salesforce/wikitext`` dataset, config
``wikitext-2-raw-v1``: ``--wt2-dir`` holds its ``train-*.parquet`` and ``test-*.parquet``.

    python3 build_gptq_corpus.py TOKENIZER_DIR corpus.pt --wt2-dir DIR
    python3 build_gptq_corpus.py TOKENIZER_DIR chat_eval.pt --corpus corpus.pt --chat-prompts conversations.jsonl [--chat-rows 8]
"""
import argparse
import hashlib
import json
import os
import sys
import sysconfig
import time
from pathlib import Path

import numpy as np
import torch

SEQ_LEN = 512
N_PER_DOMAIN = 256
CHAT_WRAPPER_PROMPT = "Write out the following document."
CODE_EVAL = ("difflib.py", "inspect.py", "argparse.py")


def row_prefix(tok) -> list[int]:
    """Token ids every corpus row starts with: the tokenizer's BOS when it has one, else nothing.

    Gemma-family models need BOS at position 0 (without it the BF16 WikiText-2 perplexity is in the
    hundreds), and their tokenizers do not add it on ``encode``.  Position 0 is never a scored target,
    so the prefix changes the context of every row, not the number of scored tokens.
    """
    return [] if tok.bos_token_id is None else [int(tok.bos_token_id)]


def chat_wrapper_prefix(tok, prompt: str = CHAT_WRAPPER_PROMPT, seq_len: int = SEQ_LEN) -> list[int]:
    """Chat-template turn prefix for instruction-tuned checkpoints (e.g. Gemma-4 -it).

    Renders a single user turn with ``add_generation_prompt=True`` so every prose/code row enters
    the model turn in-distribution, starting with BOS once when the tokenizer defines one.
    """
    if not getattr(tok, "chat_template", None):
        raise ValueError("the tokenizer has no chat_template; --chat-template needs one")
    text = tok.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )
    ids = list(tok.encode(text, add_special_tokens=False))
    bos = row_prefix(tok)
    if bos and ids[: len(bos)] != bos:
        ids = bos + ids
    if not ids or len(ids) >= seq_len // 2:
        raise ValueError(f"chat wrapper prefix length {len(ids)} is invalid for seq_len={seq_len}")
    return ids


def chunk_rows(ids: list[int], prefix: list[int], seq_len: int = SEQ_LEN) -> list[list[int]]:
    """Disjoint ``seq_len``-token rows: ``prefix`` plus the next ``seq_len - len(prefix)`` ids each."""
    body = seq_len - len(prefix)
    return [prefix + list(ids[i * body : (i + 1) * body]) for i in range(len(ids) // body)]


def sha256_ids(rows):
    return hashlib.sha256(np.asarray(rows, dtype=np.int32).tobytes()).hexdigest()


def ngrams(rows, n=6):
    return {tuple(int(x) for x in r[i : i + n]) for r in rows for i in range(max(0, len(r) - n + 1))}


def overlaps(row, grams, n=6):
    return any(tuple(int(x) for x in row[i : i + n]) in grams for i in range(max(0, len(row) - n + 1)))


def read_chat_prompts(path: str) -> list[list[dict]]:
    """Conversations (message lists) from a jsonl file; any other line shape is a ValueError."""
    conversations = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        if isinstance(item.get("messages"), list):
            messages = item["messages"]
        elif isinstance(item.get("prompt"), str):
            messages = [{"role": "user", "content": item["prompt"]}]
            if isinstance(item.get("response"), str):
                messages.append({"role": "assistant", "content": item["response"]})
        else:
            raise ValueError(f"{path}:{n}: need a 'messages' list or a 'prompt' string")
        if not messages or any(not isinstance(m, dict) or not isinstance(m.get("role"), str)
                               or not isinstance(m.get("content"), str) for m in messages):
            raise ValueError(f"{path}:{n}: every message needs string 'role' and 'content'")
        conversations.append(messages)
    return conversations


def _render_conversation(tok, messages: list[dict]) -> str:
    """Render one conversation, keeping the generation-prompt turn header before the final assistant reply."""
    if len(messages) >= 2 and messages[-1].get("role") == "assistant":
        try:
            prompt = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
            return prompt + messages[-1]["content"]
        except TypeError:
            pass
    return tok.apply_chat_template(messages, tokenize=False)


def build_chat_eval_rows(tok, conversations: list[list[dict]], n_rows: int, seq_len: int = SEQ_LEN) -> list[list[int]]:
    """``n_rows`` rows of ``seq_len`` tokens of rendered conversations; each row starts at a conversation boundary."""
    if not getattr(tok, "chat_template", None):
        raise ValueError("the tokenizer has no chat_template; the chat eval domain needs one")
    prefix = row_prefix(tok)
    rows, cur = [], []
    for messages in conversations:
        text = _render_conversation(tok, messages)
        ids = list(tok.encode(text, add_special_tokens=False))
        if cur and prefix and ids[: len(prefix)] == prefix:
            ids = ids[len(prefix) :]
        cur += ids
        if prefix and cur[: len(prefix)] != prefix:
            cur = prefix + cur
        if len(cur) >= seq_len:
            rows.append(cur[:seq_len])
            cur = []
            if len(rows) == n_rows:
                return rows
    raise ValueError(f"the chat prompts give {len(rows)} rows of {seq_len} tokens, need {n_rows}; add conversations")


def build_chat_eval(tok_dir: str, corpus_path: str, prompts: str, out_path: str, n_rows: int):
    """Write the standalone chat eval file for ``corpus_path``'s calibration rows (see the module docstring)."""
    from transformers import AutoTokenizer

    if os.path.exists(out_path):
        raise SystemExit(f"{out_path} exists; refusing to overwrite a pinned eval file")
    tok = AutoTokenizer.from_pretrained(tok_dir)
    corpus = torch.load(corpus_path, map_location="cpu", weights_only=True)
    rows = build_chat_eval_rows(tok, read_chat_prompts(prompts), n_rows)
    cal_meta = corpus.get("meta", {})
    cal_start = int(cal_meta.get("eval_start_pos", 0)) if cal_meta.get("chat_template_wrapped") else 0
    cal_for_overlap = [r[cal_start:] for r in corpus["cal_rows"]] if cal_start else corpus["cal_rows"]
    shared = ngrams(rows) & ngrams(cal_for_overlap)
    if shared:
        raise ValueError(f"the chat eval rows share {len(shared)} 6-grams with the calibration rows; change the prompts")
    meta = {"tokenizer_dir": Path(tok_dir).name, "seq_len": SEQ_LEN, "n_rows": n_rows,
            "ood_chat_eval_sha256": sha256_ids(rows),
            "chat_template_sha256": hashlib.sha256(json.dumps(tok.chat_template, sort_keys=True).encode()).hexdigest(),
            "prompts_file": Path(prompts).name, "cal_sha256": corpus["meta"]["cal_sha256"],
            "cal_overlap_unique_6grams": 0}
    tmp = out_path + ".tmp"
    torch.save({"ood_chat_eval_rows": rows, "meta": meta}, tmp)
    os.replace(tmp, out_path)
    print(json.dumps(meta, indent=2))


def find_parquet(wt2_dir: str, split: str) -> str:
    root = Path(wt2_dir)
    found = sorted(root.glob(f"{split}-*.parquet")) or sorted(root.glob(f"*/{split}-*.parquet"))
    if len(found) != 1:
        raise SystemExit(f"expected one {split}-*.parquet under {wt2_dir}, found {[str(p) for p in found]}")
    return str(found[0])


def build(tok_dir: str, out_path: str, wt2_dir: str, chat_template: bool = False):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    if os.path.exists(out_path):
        raise SystemExit(f"{out_path} exists; refusing to overwrite a pinned corpus")
    WT2_TRAIN = find_parquet(wt2_dir, "train")
    WT2_TEST = find_parquet(wt2_dir, "test")
    tok = AutoTokenizer.from_pretrained(tok_dir)
    stdlib = Path(sysconfig.get_paths()["stdlib"])

    def txt_parquet(p):
        return "\n".join(x for x in pq.read_table(p)["text"].to_pylist() if x and x.strip())

    prefix = chat_wrapper_prefix(tok) if chat_template else row_prefix(tok)
    content_start = len(prefix) if chat_template else 0
    wt_eval = chunk_rows(tok.encode(txt_parquet(WT2_TEST), add_special_tokens=False), prefix)[:4]
    code_txt = "\n\n".join((stdlib / f).read_text(errors="ignore") for f in CODE_EVAL)
    code_eval = chunk_rows(tok.encode(code_txt, add_special_tokens=False), prefix)[:4]
    if len(wt_eval) != 4 or len(code_eval) != 4:
        raise ValueError(f"an eval source is shorter than 4 x {SEQ_LEN} tokens")
    eval_grams = ngrams([r[content_start:] for r in wt_eval + code_eval])

    # Prose: strided over the whole WT2 train split (Exp 19 Pilot 1 recipe).
    wt_train = chunk_rows(tok.encode(txt_parquet(WT2_TRAIN), add_special_tokens=False), prefix)
    n_avail = len(wt_train)
    stride = max(1, n_avail // (N_PER_DOMAIN + 32))
    prose, used = [], set()
    for j in list(range(0, n_avail, stride)) + list(range(n_avail)):
        if len(prose) == N_PER_DOMAIN:
            break
        if j in used:
            continue
        used.add(j)
        row = wt_train[j]
        if not overlaps(row[content_start:], eval_grams):
            prose.append(row)
    if len(prose) != N_PER_DOMAIN:
        raise ValueError(f"found {len(prose)} prose rows without eval overlap, need {N_PER_DOMAIN}")

    # Code: whole stdlib, seed-101 shuffled file order, <= 2 disjoint chunks per file (Pilot B recipe).
    files = [p for p in sorted(stdlib.rglob("*.py"))
             if "test" not in p.parts and "idlelib" not in p.parts and p.name not in CODE_EVAL]
    order = np.random.default_rng(101).permutation(len(files))
    code, files_used = [], []
    for i in order:
        if len(code) == N_PER_DOMAIN:
            break
        txt = files[i].read_text(encoding="utf-8", errors="ignore")
        if len(txt) < 1200:
            continue
        added = 0
        for row in chunk_rows(tok.encode(txt, add_special_tokens=False), prefix):
            if added == 2 or len(code) == N_PER_DOMAIN:
                break
            if not overlaps(row[content_start:], eval_grams):
                code.append(row)
                added += 1
        if added:
            files_used.append(str(files[i].relative_to(stdlib)))
    if len(code) != N_PER_DOMAIN:
        raise ValueError(f"found {len(code)} stdlib code rows, need {N_PER_DOMAIN}")

    cal = [r for pair in zip(prose, code) for r in pair]  # even = prose, odd = code
    if any(overlaps(r[content_start:], eval_grams) for r in cal):
        raise ValueError("a calibration row shares a 6-gram with an eval set")
    chat_meta = {}
    if chat_template:
        chat_meta = {
            "chat_template_wrapped": True,
            "chat_wrapper_prompt": CHAT_WRAPPER_PROMPT,
            "chat_template_sha256": hashlib.sha256(json.dumps(tok.chat_template, sort_keys=True).encode()).hexdigest(),
            "eval_start_pos": len(prefix),
        }
    meta = {
        "tokenizer_dir": Path(tok_dir).name,
        "tokenizer_class": type(tok).__name__,
        "seq_len": SEQ_LEN,
        "row_prefix_ids": prefix,
        **chat_meta,
        "n_seqs_total": len(cal),
        "non_pos0_tokens_total": len(cal) * (SEQ_LEN - 1),
        "cal_sha256": sha256_ids(cal),
        "wt_eval_sha256": sha256_ids(wt_eval),
        "code_eval_sha256": sha256_ids(code_eval),
        "overlap_wt2_eval_6gram": 0,
        "overlap_code_eval_6gram": 0,
        "stdlib_code_files_used": len(files_used),
        "python": sys.version.split()[0],
        "build_sec": round(time.perf_counter() - t0, 2),
    }
    tmp = out_path + ".tmp"
    torch.save({"cal_rows": cal, "wt_eval_rows": wt_eval, "code_eval_rows": code_eval, "meta": meta}, tmp)
    os.replace(tmp, out_path)
    print(json.dumps(meta, indent=2))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tokenizer_dir", help="folder with the model's tokenizer files")
    ap.add_argument("out", help="corpus.pt (or, with --chat-prompts, the chat eval file) to write; refuses to overwrite")
    ap.add_argument("--wt2-dir", help="folder with the WikiText-2 raw train and test parquet files (corpus build)")
    ap.add_argument("--chat-prompts", help="jsonl of conversations: write the standalone chat eval file instead")
    ap.add_argument("--corpus", help="with --chat-prompts: the corpus.pt whose calibration rows the chat rows must avoid")
    ap.add_argument("--chat-rows", type=int, default=8, help="with --chat-prompts: number of 512-token rows")
    ap.add_argument("--chat-template", action="store_true",
                    help="wrap each prose/code row with the tokenizer's chat_template (for -it checkpoints such as Gemma-4)")
    args = ap.parse_args(argv)
    if args.chat_prompts:
        if not args.corpus:
            ap.error("--chat-prompts needs --corpus")
        return build_chat_eval(args.tokenizer_dir, args.corpus, args.chat_prompts, args.out, args.chat_rows)
    if not args.wt2_dir:
        ap.error("--wt2-dir is required to build a corpus")
    return build(args.tokenizer_dir, args.out, args.wt2_dir, chat_template=args.chat_template)


if __name__ == "__main__":
    main()
