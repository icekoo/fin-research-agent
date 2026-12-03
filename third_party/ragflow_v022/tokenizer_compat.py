"""Explicit Windows adaptation, NOT the upstream RagTokenizer.

Only blockType's tokenize/tag interface is used. Structural algorithms are
upstream; token categories may differ. No claim of full DeepDoc equivalence.
"""
import jieba
import jieba.posseg


class TokenizerCompat:
    @staticmethod
    def tokenize(text):
        return ' '.join(jieba.cut(text))

    @staticmethod
    def tag(text):
        return next(iter(jieba.posseg.cut(text))).flag if text else ''


rag_tokenizer=TokenizerCompat()
