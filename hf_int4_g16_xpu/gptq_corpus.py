"""Calibration and evaluation corpus for ``quantize_gptq.py``, for any tokenizer.

Written for the Exp 19 recipe; the token ids depend on the tokenizer, so KL numbers compare only
inside one model family.
  eval: 4 x 512 tokens of WikiText-2 test, 4 x 512 tokens of difflib.py + inspect.py + argparse.py
  cal:  256 x 512 WikiText-2 train prose rows (strided) interleaved with 256 x 512 Python-stdlib code
        rows (files in seed-101 shuffled order, at most 2 chunks per file)
  every calibration row has zero 6-gram overlap with both eval sets (checked; a ValueError, never an assert)

The code rows come from the interpreter's own standard library, so build the corpus with the same
Python version every time (the pinned image has Python 3.12.3).  ``meta`` records the version and
the SHA-256 of every row set.  WikiText-2 comes from the ``Salesforce/wikitext`` dataset, config
``wikitext-2-raw-v1``: ``--wt2-dir`` holds its ``train-*.parquet`` and ``test-*.parquet``.

    python3 build_gptq_corpus.py TOKENIZER_DIR corpus.pt --wt2-dir DIR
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
CODE_EVAL = ("difflib.py", "inspect.py", "argparse.py")


def sha256_ids(rows):
    return hashlib.sha256(np.asarray(rows, dtype=np.int32).tobytes()).hexdigest()


def ngrams(rows, n=6):
    return {tuple(int(x) for x in r[i : i + n]) for r in rows for i in range(max(0, len(r) - n + 1))}


def overlaps(row, grams, n=6):
    return any(tuple(int(x) for x in row[i : i + n]) in grams for i in range(max(0, len(row) - n + 1)))


def find_parquet(wt2_dir: str, split: str) -> str:
    root = Path(wt2_dir)
    found = sorted(root.glob(f"{split}-*.parquet")) or sorted(root.glob(f"*/{split}-*.parquet"))
    if len(found) != 1:
        raise SystemExit(f"expected one {split}-*.parquet under {wt2_dir}, found {[str(p) for p in found]}")
    return str(found[0])


def build(tok_dir: str, out_path: str, wt2_dir: str):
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

    wt_test = tok.encode(txt_parquet(WT2_TEST), add_special_tokens=False)
    wt_eval = [wt_test[i * SEQ_LEN : (i + 1) * SEQ_LEN] for i in range(4)]
    code_txt = "\n\n".join((stdlib / f).read_text(errors="ignore") for f in CODE_EVAL)
    code_all = tok.encode(code_txt, add_special_tokens=False)
    code_eval = [code_all[i * SEQ_LEN : (i + 1) * SEQ_LEN] for i in range(4)]
    if any(len(r) != SEQ_LEN for r in wt_eval + code_eval):
        raise ValueError(f"an eval source is shorter than 4 x {SEQ_LEN} tokens")
    eval_grams = ngrams(wt_eval + code_eval)

    # Prose: strided over the whole WT2 train split (Exp 19 Pilot 1 recipe).
    wt_train = tok.encode(txt_parquet(WT2_TRAIN), add_special_tokens=False)
    n_avail = len(wt_train) // SEQ_LEN
    stride = max(1, n_avail // (N_PER_DOMAIN + 32))
    prose, used = [], set()
    for j in list(range(0, n_avail, stride)) + list(range(n_avail)):
        if len(prose) == N_PER_DOMAIN:
            break
        if j in used:
            continue
        used.add(j)
        row = wt_train[j * SEQ_LEN : (j + 1) * SEQ_LEN]
        if not overlaps(row, eval_grams):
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
        ids = tok.encode(txt, add_special_tokens=False)
        added = 0
        for c in range(len(ids) // SEQ_LEN):
            if added == 2 or len(code) == N_PER_DOMAIN:
                break
            row = ids[c * SEQ_LEN : (c + 1) * SEQ_LEN]
            if not overlaps(row, eval_grams):
                code.append(row)
                added += 1
        if added:
            files_used.append(str(files[i].relative_to(stdlib)))
    if len(code) != N_PER_DOMAIN:
        raise ValueError(f"found {len(code)} stdlib code rows, need {N_PER_DOMAIN}")

    cal = [r for pair in zip(prose, code) for r in pair]  # even = prose, odd = code
    if any(overlaps(r, eval_grams) for r in cal):
        raise ValueError("a calibration row shares a 6-gram with an eval set")
    meta = {
        "tokenizer_dir": Path(tok_dir).name,
        "tokenizer_class": type(tok).__name__,
        "seq_len": SEQ_LEN,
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
    ap.add_argument("out", help="corpus.pt to write; refuses to overwrite")
    ap.add_argument("--wt2-dir", required=True, help="folder with the WikiText-2 raw train and test parquet files")
    args = ap.parse_args(argv)
    return build(args.tokenizer_dir, args.out, args.wt2_dir)


if __name__ == "__main__":
    main()
