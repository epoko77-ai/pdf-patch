"""Korean form display formats. Identifiers are strings so leading zeroes survive."""

from __future__ import annotations

import re
from datetime import date

from .i18n import tr

_DIGITS = "영일이삼사오육칠팔구"
_LARGE = ("", "만", "억", "조", "경", "해")
_AREA_CODES = set("031 032 033 041 042 043 044 051 052 053 054 055 061 062 063 064 070".split())


def amount_words(value: str | int, *, ilgeum: bool = False) -> str:
    """Spell a nonnegative whole won amount, retaining 일 before unit positions."""
    raw = str(value).strip()
    if not re.fullmatch(r"(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)", raw):
        raise ValueError("invalid won amount")
    digits = raw.replace(",", "").lstrip("0") or "0"
    if len(digits) > 4 * len(_LARGE):
        raise ValueError("won amount too large")
    words = []
    for i, end in enumerate(range(len(digits), 0, -4)):
        group = digits[max(0, end - 4):end]
        units = ("천", "백", "십", "")[-len(group):]
        part = "".join(_DIGITS[int(d)] + unit for d, unit in zip(group, units) if d != "0")
        if part:
            words.append(part + _LARGE[i])
    text = "".join(reversed(words)) or "영"
    return f"일금 {text} 원정" if ilgeum else f"금 {text}원정"


def _digits(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("identifier must be text")
    digits = re.sub(r"[\s-]+", "", value)
    if not re.fullmatch(r"[0-9]+", digits):
        raise ValueError("invalid identifier")
    return digits


def _group(value: str, sizes: tuple[int, ...]) -> str:
    digits = _digits(value)
    if len(digits) != sum(sizes):
        raise ValueError("invalid identifier length")
    parts, start = [], 0
    for size in sizes:
        parts.append(digits[start:start + size])
        start += size
    return "-".join(parts)


def resident_number(value: str) -> str:
    return _group(value, (6, 7))


def mobile_phone(value: str) -> str:
    digits = _digits(value)
    if not re.fullmatch(r"(?:010[0-9]{8}|01[16789][0-9]{7,8})", digits):
        raise ValueError("invalid mobile phone")
    return _group(digits, (3, len(digits) - 7, 4))


def landline(value: str) -> str:
    digits = _digits(value)
    area = digits[:2] if digits.startswith("02") else digits[:3]
    if area != "02" and area not in _AREA_CODES:
        raise ValueError("invalid area code")
    middle = len(digits) - len(area) - 4
    if middle not in (3, 4):
        raise ValueError("invalid landline length")
    return _group(digits, (len(area), middle, 4))


def business_number(value: str) -> str:
    return _group(value, (3, 2, 5))


def corporate_number(value: str) -> str:
    return _group(value, (6, 7))


def postal_code(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{5}", value.strip()):
        raise ValueError("invalid postal code")
    return value.strip()


def split_date(value: str | date, *, today: date | None = None) -> tuple[str, str, str]:
    """Return the unpadded components for separate 년, 월 and 일 blanks."""
    if isinstance(value, str):
        s = value.strip()
        if s == "오늘":
            value = today or date.today()
        else:
            patterns = (r"([0-9]{4})([0-9]{2})([0-9]{2})",
                        r"([0-9]{4})\s*([./-])\s*([0-9]{1,2})\s*\2\s*([0-9]{1,2})\.?",
                        r"([0-9]{4})\s*년\s*([0-9]{1,2})\s*월\s*([0-9]{1,2})\s*일")
            for pattern in patterns:
                match = re.fullmatch(pattern, s)
                if match:
                    numbers = [int(v) for v in match.groups() if v.isdigit()]
                    try:
                        value = date(*numbers)
                    except ValueError:
                        raise ValueError("invalid calendar date") from None
                    break
    if not isinstance(value, date):
        raise ValueError("invalid calendar date")
    return f"{value.year:04}", str(value.month), str(value.day)


def format_date(value: str | date, *, today: date | None = None) -> str:
    return ". ".join(split_date(value, today=today)) + "."


def add_parser(sub) -> None:
    formats = {"amount": amount_words, "ilgeum": lambda v: amount_words(v, ilgeum=True),
               "resident": resident_number, "mobile": mobile_phone, "landline": landline,
               "business": business_number, "corporate": corporate_number, "date": format_date,
               "date-parts": lambda v: " ".join(split_date(v)), "postal": postal_code}
    parser = sub.add_parser("kformat", help=tr("help.kformat"))
    parser.add_argument("format", choices=formats)
    parser.add_argument("value", help=tr("help.formatValue"))

    def run(args):
        print(formats[args.format](args.value))
        return 0

    parser.set_defaults(func=run)
