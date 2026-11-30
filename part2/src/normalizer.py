import re
import html
import unicodedata

CHARS = str.maketrans({
    "ي": "ی", "ى": "ی", "ك": "ک", "ة": "ه", "ۀ": "ه",
    "أ": "ا", "إ": "ا", "ٱ": "ا", "ؤ": "و",
    **{d: str(i) for i, d in enumerate("۰۱۲۳۴۵۶۷۸۹")},
    **{d: str(i) for i, d in enumerate("٠١٢٣٤٥٦٧٨٩")},
})
JUNK = re.compile(r"[\u064b-\u065f\u0670\u0640\u200b\u200d\u200e\u200f\ufeff]")  # diacritics, tatweel, invisible
REPEAT = re.compile(r"([\u0600-\u06ff])\1{2,}")
SPACES = re.compile(r"[\s\u200c]*\s[\s\u200c]*")  # spaces, with any zwnj next to them
ZWNJ_RUN = re.compile(r"\u200c+")

def normalize(text, collapse_repeats=False):
    if not isinstance(text, str):
        return text
    while "&" in text and html.unescape(text) != text:  # some texts are escaped 2-3 times
        text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text)  # presentation forms (ﮐﺘﺎﺏ) -> normal letters
    text = JUNK.sub("", text.translate(CHARS))
    if collapse_repeats:
        text = REPEAT.sub(r"\1", text)  # خیلیییی -> خیلی
    text = ZWNJ_RUN.sub("\u200c", SPACES.sub(" ", text))
    return text.strip(" \u200c")
