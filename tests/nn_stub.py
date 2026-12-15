"""A tiny stand-in for a Hugging Face tokenizer, shared by the Phase 2 data tests."""

from typing import Any

CLS, SEP = 1, 2


class CharTokenizer:
    cls_token_id = CLS
    sep_token_id = SEP

    def __call__(self, texts: list[str], **kwargs: Any) -> dict[str, list[list[int]]]:
        assert kwargs.get("add_special_tokens") is False
        return {"input_ids": [[ord(c) + 10 for c in t] for t in texts]}

    def num_special_tokens_to_add(self, pair: bool = False) -> int:
        return 3 if pair else 2


TOK = CharTokenizer()
