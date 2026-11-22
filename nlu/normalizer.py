"""Conservative Unicode normalization for Persian shopping requests."""
import re
import unicodedata

_TRANSLATE = str.maketrans(
    "يىك۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩٫٬％﹐？?؛",
    "ییک01234567890123456789.,%,؟؟;",
)
_JOINER = "\u200c"


def normalize(text: str) -> str:
    """Keep words, negation, decimal punctuation and meaningful half-spaces."""
    if not isinstance(text, str):
        raise TypeError("Query must be a string.")
    text = unicodedata.normalize("NFC", text).translate(_TRANSLATE)
    text = text.replace("ـ", "").replace("\ufeff", "")
    text = re.sub(r"[\u200e\u200f]", "", text)
    text = re.sub(_JOINER + "+", _JOINER, text)
    text = re.sub(r"(?<!\S)\u200c|\u200c(?!\S)", "", text)
    return " ".join(text.split())
