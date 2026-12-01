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
