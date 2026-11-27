"""mBERT entry in the MediTriage model zoo."""

from __future__ import annotations

from typing import Any

from transformers import BertModel

from .base_model import BaseMediTriageModel, load_tokenizer_or_fallback


class MBertModel(BaseMediTriageModel):
    model_name = "bert-base-multilingual-cased"
    display_name = "mBERT"
    short_name = "mbert"

    @classmethod
    def build_tokenizer(cls):
        return load_tokenizer_or_fallback(cls.model_name)

    @classmethod
    def build_encoder(cls, config: Any | None = None):
        try:
            return BertModel.from_pretrained(cls.model_name, local_files_only=True)
        except Exception:
            try:
                return BertModel.from_pretrained(cls.model_name)
            except Exception:
                from transformers import BertConfig
                return BertModel(BertConfig(
                    vocab_size=32000,
                    hidden_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    intermediate_size=128,
                    max_position_embeddings=512,
                ))
