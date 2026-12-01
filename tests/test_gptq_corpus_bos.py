"""Corpus rows carry the tokenizer's BOS, and the GPTQ driver refuses rows that do not."""
import pytest

from hf_int4_g16_xpu import gptq_corpus, gptq_family


class Tok:
    def __init__(self, bos):
        self.bos_token_id = bos
        self.chat_template = "t"

    def apply_chat_template(self, messages, tokenize=False):
        return " ".join(m["content"] for m in messages)

    def encode(self, text, add_special_tokens=False):
        return [10 + (ord(c) % 50) for c in text]


def test_rows_start_with_bos_and_keep_length():
    rows = gptq_corpus.chunk_rows(list(range(100, 140)), [2], seq_len=8)
    assert all(len(r) == 8 and r[0] == 2 for r in rows)
    assert [x for r in rows for x in r[1:]] == list(range(100, 135))


def test_no_bos_tokenizer_keeps_plain_slices():
    ids = list(range(100, 140))
    assert gptq_corpus.row_prefix(Tok(None)) == []
    assert gptq_corpus.chunk_rows(ids, [], seq_len=8) == [ids[i:i + 8] for i in range(0, 40, 8)]


def test_chat_rows_start_with_bos_once():
    conversations = [[{"role": "user", "content": "x" * 300}]] * 8
    rows = gptq_corpus.build_chat_eval_rows(Tok(2), conversations, 2, seq_len=512)
    assert all(r[0] == 2 and r[1] != 2 for r in rows)


def test_driver_refuses_rows_without_bos():
    with pytest.raises(ValueError, match="BOS prefix"):
        gptq_family.check_row_prefix([2], {"cal": [[2, 5, 6], [5, 6, 7]], "wt2": [[2, 1, 1]]})
    gptq_family.check_row_prefix([2], {"cal": [[2, 5, 6]], "wt2": [[2, 1, 1]]})
    gptq_family.check_row_prefix([], {"cal": [[5, 6, 7]]})


class ChatTok(Tok):
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        out = " ".join(m["content"] for m in messages)
        return out + (" <model>" if add_generation_prompt else "")


def test_chat_wrapper_prefix_adds_bos_once_and_refuses_missing_template():
    pref = gptq_corpus.chat_wrapper_prefix(ChatTok(2), prompt="hi")
    assert pref[0] == 2 and pref[1] != 2
    no_tpl = ChatTok(2)
    no_tpl.chat_template = None
    with pytest.raises(ValueError, match="chat_template"):
        gptq_corpus.chat_wrapper_prefix(no_tpl)


def test_resolve_eval_starts_accepts_chat_wrapped_and_fails_closed():
    rp = [2, 10, 11, 12]
    row = rp + [20] * (gptq_family.SEQ_LEN - len(rp))
    meta = {"chat_template_wrapped": True, "row_prefix_ids": rp, "eval_start_pos": len(rp)}
    starts = gptq_family.resolve_eval_starts(meta, [row], {"wt2": [row], "code": [row], "ood_chat": [row]}, [2])
    assert starts == {"wt2": 4, "code": 4, "ood_chat": 1}

    bad_row = [2, 99, 11, 12] + [20] * (gptq_family.SEQ_LEN - 4)
    with pytest.raises(ValueError, match="missing meta.row_prefix_ids"):
        gptq_family.resolve_eval_starts(meta, [bad_row], {"wt2": [row], "code": [row]}, [2])

    with pytest.raises(ValueError, match="invalid meta.eval_start_pos"):
        gptq_family.resolve_eval_starts({**meta, "eval_start_pos": 5}, [row], {"wt2": [row], "code": [row]}, [2])

    with pytest.raises(ValueError, match="does not start with BOS"):
        gptq_family.resolve_eval_starts({**meta, "row_prefix_ids": [9, 10, 11, 12]}, [row], {"wt2": [row], "code": [row]}, [2])


def test_blk32_bootstrap_supports_chat_window_length():
    import numpy as np
    a = np.linspace(0.1, 0.2, 4 * 493)
    b = np.linspace(0.3, 0.4, 4 * 493)
    out = gptq_family.blk32_paired_ci_windowed(a, b, n_boot=200, win_len=493)
    assert out["significant"] and out["delta_a_minus_b"] < 0


def test_chat_eval_rows_never_inject_second_bos_and_use_add_generation_prompt():
    class GenTok(ChatTok):
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
            return "<bos> " + " ".join(m["content"] for m in messages) + (" <gen> " if add_generation_prompt else "")
        def encode(self, text, add_special_tokens=False):
            out = []
            for tok in text.split():
                if tok == "<bos>": out.append(2)
                elif tok == "<gen>": out.append(99)
                else: out.extend(10 + (ord(c) % 50) for c in tok)
            return out
    convs = [[{"role": "user", "content": "ask " * 40}, {"role": "assistant", "content": "ans " * 60}]] * 6
    rows = gptq_corpus.build_chat_eval_rows(GenTok(2), convs, 2, seq_len=512)
    assert all(r[0] == 2 and r.count(2) == 1 and 99 in r for r in rows)
