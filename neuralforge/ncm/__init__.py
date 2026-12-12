"""Next-Concept Modeling: answer a problem as a few rounds of concepts, coarse to fine, instead of one token at a time.

Written from the description in "Next-Concept Modeling" (Hazy Research, arXiv 2610.14162,
https://github.com/HazyResearch/ncm, MIT). No upstream code is used.
"""
from .baseline import TokenByToken, matching_width
from .generator import ConceptGenerator
from .tokenizer import ConceptTokenizer

__all__ = ["ConceptGenerator", "ConceptTokenizer", "TokenByToken", "matching_width"]
