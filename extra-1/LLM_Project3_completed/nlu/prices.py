"""Resolve a grounded monetary mention. Only the LLM assigns its semantic role."""
import re
from decimal import Decimal

from .normalizer import normalize
from .query_schema import PriceMention

_SMALL = dict(zip(
    "صفر یک دو سه چهار پنج شش هفت هشت نه ده یازده دوازده سیزده چهارده پانزده شانزده هفده هجده نوزده".split(),
    range(20),
))
_SMALL.update({"بیست": 20, "سی": 30, "چهل": 40, "پنجاه": 50, "شصت": 60,
               "هفتاد": 70, "هشتاد": 80, "نود": 90, "صد": 100, "یکصد": 100,
               "دویست": 200, "سیصد": 300, "چهارصد": 400, "پانصد": 500,
               "ششصد": 600, "هفتصد": 700, "هشتصد": 800, "نهصد": 900})
_SMALL.update({"پونصد": 500, "پونزده": 15, "شیش": 6, "شیشصد": 600})
_SCALE = {"هزار": 1000, "میلیون": 10**6, "میلیارد": 10**9}
_DIGITS = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
_CURRENCIES = {"تومان", "تومن", "ریال"}
_AMBIGUOUS = "مقدار، واحد یا دامنهٔ قیمت روشن نیست؛ لطفاً بودجه را با واحد کامل بنویسید."


def _number(token: str) -> bool:
    return token in _SMALL or token in _SCALE or token == "نیم" or bool(re.search(r"\d", token))


def _coefficient(tokens: list[str]) -> Decimal:
    value = Decimal(0)
    previous = Decimal("Infinity")
    for i, token in enumerate(tokens):
        if i % 2:
            if token != "و":
                raise ValueError
            continue
        if re.fullmatch(_DIGITS, token):
            part = Decimal(token.replace(",", ""))
        elif token == "نیم":
            part = Decimal("0.5")
        else:
            part = Decimal(_SMALL[token])
        if part >= previous:
            raise ValueError
        previous = part
        value += part
    if not tokens or tokens[-1] == "و":
        raise ValueError
    return value


def _amount(tokens: list[str], shared_scale: int, shared_currency: str | None) -> Decimal:
    """Read descending named scales, with a trailing half of the final scale."""
    currency = tokens[-1] if tokens and tokens[-1] in _CURRENCIES else shared_currency
    words = tokens[:-1] if tokens and tokens[-1] in _CURRENCIES else tokens
    value = Decimal(0)
    start = 0
    last_scale = None
    for index, word in enumerate(words):
        if word not in _SCALE:
            continue
        scale = _SCALE[word]
        group = words[start:index]
        if last_scale is not None:
            if scale >= last_scale or group[:1] != ["و"] or len(group) < 2:
                raise ValueError
            group = group[1:]
        value += _coefficient(group or ["یک"]) * scale
        start, last_scale = index + 1, scale
    tail = words[start:]
    if last_scale is None:
        value = _coefficient(tail) * shared_scale
    elif tail == ["و", "نیم"]:
        value += Decimal("0.5") * last_scale
    elif tail:
        raise ValueError
    unscaled = last_scale is None and shared_scale == 1
    if unscaled and (currency is None or currency == "تومن" and value < 1000):
        raise ValueError
    amount = value / (10 if currency == "ریال" else 1)
    if amount > 10**15 or amount != amount.quantize(Decimal(".1")):
        raise ValueError
    return amount


def _tokens(expression: str) -> list[str]:
    text = normalize(expression).replace("\u200c", " ")
    if re.search(r"دلار|یورو|لیر|درهم|دینار|پوند|سنت|USD|EUR|[$€£]|خورده|خرده|نصف|ربع", text, re.I):
        raise ValueError
    # A possessive/emphatic suffix frequently follows a scale in spoken Persian.
    text = re.sub(r"(میلیون|میلیارد|هزار|تومان|تومن|ریال)(?:م|ی)?\b", r"\1", text)
    text = re.sub(r"(?<=\d)(?=[آ-ی])|(?<=[آ-ی])(?=\d)", " ", text)
    tokens = text.strip(" ،,؟!.").split()
    indices = [i for i, t in enumerate(tokens) if _number(t) or t in _CURRENCIES]
    if not indices:
        raise ValueError
    # An unfamiliar amount word before a recognized scale must not silently disappear.
    prefix = {"از", "تا", "بین", "حداکثر", "حداقل", "بیشتر", "بالاتر", "کمتر", "پایین", "تر",
              "زیر", "بالای", "سقف", "حدود", "حدوداً", "تقریباً", "دقیقاً", "تقریبا", "دقیقا",
              "حوالی", "حول", "وحوش", "قیمت", "قیمتش", "قیمتشم", "قیمتی", "بودجه", "بودجه‌ام",
              "بودجم", "نهایتاً", "نهایت", "فقط", "با", "و", "الی", "حد", "اکثر", "اقل"}
    if any(t not in prefix for t in tokens[:indices[0]]):
        raise ValueError
    suffix = {"م", "هم", "بیشتر", "کمتر", "از", "بالا", "پایین", "باشه", "باشد", "نباشه",
              "نباشد", "نمی", "دم", "دهم", "میدم", "پردازم", "نیست", "تجاوز", "نکنه", "نکند"}
    if any(t not in suffix for t in tokens[indices[-1]+1:]):
        raise ValueError
    # Keep everything between the first and last amount token so unknown syntax fails closed.
    return tokens[indices[0]:indices[-1] + 1]


def resolve_price(mention: PriceMention | None) -> tuple[dict, str | None]:
    """Return base toman bounds, or preserve the quote and request clarification."""
    if mention is None:
        return {}, None
    result = {"price_expression": mention.expression}
    if mention.kind == "uncertain":
        return result, _AMBIGUOUS
    try:
        tokens = _tokens(mention.expression)
        if mention.kind == "range":
            if "تا" in tokens:
                cut = tokens.index("تا")
            elif "بین" in mention.expression and tokens.count("و") == 1:
                cut = tokens.index("و")
            else:
                raise ValueError
            left, right = tokens[:cut], tokens[cut + 1:]
            currency = right[-1] if right and right[-1] in _CURRENCIES else None
            right_number = right[:-1] if currency else right
            if not set(left) & (_CURRENCIES | _SCALE.keys()) and sum(t in _SCALE for t in right_number) > 1:
                raise ValueError
            scale = _SCALE.get(right_number[-1], 1)
            lo = _amount(left, scale if not set(left) & _CURRENCIES else 1, currency)
            left_currency = left[-1] if left and left[-1] in _CURRENCIES else None
            hi = _amount(right, 1, left_currency)
        else:
            value = _amount(tokens, 1, None)
            if mention.kind == "approximate":
                return result, None
            lo = value if mention.kind in {"minimum", "exact"} else None
            hi = value if mention.kind in {"maximum", "exact"} else None
        if lo is not None and hi is not None and lo > hi:
            raise ValueError
        flags = (mention.lower_inclusive, mention.upper_inclusive)
        if any(v is not None and f is None for v, f in zip((lo, hi), flags)):
            raise ValueError
        if lo is not None and lo == hi and not all(flags):
            raise ValueError
    except (ValueError, KeyError, IndexError, ArithmeticError):
        return result, _AMBIGUOUS
    result.update(price_currency="TOMAN", price_unit="base")
    for name, amount, flag in zip(("min", "max"), (lo, hi), flags):
        if amount is not None:
            result[f"{name}_price"] = int(amount) if amount == int(amount) else float(amount)
            result[f"{name}_price_inclusive"] = flag
    return result, None
