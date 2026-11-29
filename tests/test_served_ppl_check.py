"""``tools/served_ppl_check.py`` against a stub server that answers like vLLM's prompt_logprobs."""
from __future__ import annotations

import importlib.util
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
import torch

spec = importlib.util.spec_from_file_location("served_ppl_check", Path(__file__).resolve().parent.parent / "tools" / "served_ppl_check.py")
served = importlib.util.module_from_spec(spec)
spec.loader.exec_module(served)


@pytest.fixture
def server():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            row = body["prompt"]
            plp = [None] + [{str(t): {"logprob": -math.log(2.0)}} for t in row[1:]]  # every token has probability 1/2
            payload = json.dumps({"choices": [{"prompt_logprobs": plp}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


def _run(tmp_path, base, offline_ppl, monkeypatch):
    rows = [[1, 2, 3, 4, 5, 6]] * 2
    torch.save({"wt_eval_rows": rows, "code_eval_rows": rows}, tmp_path / "corpus.pt")
    kl = {"results": {"V2_GPTQ_W4A16": {"wt2": {"ppl": offline_ppl}, "code": {"ppl": 2.0}}}}
    (tmp_path / "kl.json").write_text(json.dumps(kl))
    monkeypatch.setattr("sys.argv", ["served_ppl_check.py", "--base", base, "--corpus", str(tmp_path / "corpus.pt"),
                                     "--kl", str(tmp_path / "kl.json"), "--arm", "V2_GPTQ_W4A16", "--out", str(tmp_path / "out.json")])
    with pytest.raises(SystemExit) as exit_info:
        served.main()
    return exit_info.value.code, json.loads((tmp_path / "out.json").read_text())


def test_matching_perplexity_passes(tmp_path, server, monkeypatch):
    code, report = _run(tmp_path, server, 2.0, monkeypatch)
    assert code == 0 and report["pass"] is True
    assert report["wt2"]["served_ppl"] == pytest.approx(2.0) and report["wt2"]["n_tokens"] == 10


def test_a_perplexity_gap_above_the_tolerance_fails(tmp_path, server, monkeypatch):
    code, report = _run(tmp_path, server, 2.1, monkeypatch)
    assert code == 1 and report["pass"] is False and report["wt2"]["rel_diff"] == pytest.approx(0.1 / 2.1, rel=1e-3)
