#!/usr/bin/env python3
"""Served-vs-offline parity for a Full-H GPTQ (v2) checkpoint.  CPU client only; needs a running vLLM server.

Sends the 8 frozen eval windows (4 WT2 + 4 code, 512 tokens each) from the corpus file as token ids
to a running vLLM server, reads prompt_logprobs, and compares the served perplexity with the
offline arm in v2_gptq_kl.json (written by quantize_gptq.py).  HF_INT4_G16_MODE=auto serves prefill
through W4A8, so compare it with V2_GPTQ_W4A8; HF_INT4_G16_MODE=w4a16 compares with V2_GPTQ_W4A16.

Usage: python3 tools/served_ppl_check.py --base http://127.0.0.1:8096 --corpus corpus.pt --kl v2_gptq_kl.json \
         --arm V2_GPTQ_W4A8 --out served_ppl.json
Exit 1 when a domain's served PPL differs from the offline PPL by more than --tol (default 1%).
"""
import argparse
import json
import math
import sys
import urllib.request

import torch


def served_nll(base, model, row, eval_start=1):
    body = {"model": model, "prompt": row, "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": 1}
    req = urllib.request.Request(base + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        plp = json.loads(r.read())["choices"][0]["prompt_logprobs"]
    if len(plp) != len(row) or plp[0] is not None:
        raise SystemExit(f"unexpected prompt_logprobs shape: {len(plp)} for {len(row)} tokens")
    out = []
    for pos in range(eval_start, len(row)):
        entry = plp[pos].get(str(row[pos]))
        if entry is None:
            raise SystemExit(f"position {pos}: actual token {row[pos]} missing from prompt_logprobs")
        out.append(-float(entry["logprob"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--model", default="default")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--kl", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--tol", type=float, default=0.01)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    corpus = torch.load(a.corpus, map_location="cpu", weights_only=True)
    eval_start = int(corpus.get("meta", {}).get("eval_start_pos", 1))
    offline = json.load(open(a.kl))["results"]
    report, ok = {"arm": a.arm, "tol": a.tol, "eval_start_pos": eval_start}, True
    for dom, key in (("wt2", "wt_eval_rows"), ("code", "code_eval_rows")):
        nll = [x for row in corpus[key] for x in served_nll(a.base, a.model, list(map(int, row)), eval_start=eval_start)]
        ppl = math.exp(sum(nll) / len(nll))
        ref = offline[a.arm][dom]["ppl"]
        rel = abs(ppl - ref) / ref
        ok &= rel <= a.tol
        report[dom] = {"served_ppl": round(ppl, 5), "offline_ppl": ref, "rel_diff": round(rel, 6), "n_tokens": len(nll)}
        print(f"{dom}: served PPL {ppl:.4f} vs offline {a.arm} {ref:.4f} (rel {rel:.4%})", flush=True)
    report["pass"] = bool(ok)
    json.dump(report, open(a.out, "w"), indent=2)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
