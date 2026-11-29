from datetime import date

import pytest

from pdf_patch import cli, kformat as k


@pytest.mark.parametrize(("value", "words"), [
    (0, "영"), ("0000", "영"), (1, "일"), (9, "구"), (10, "일십"), (11, "일십일"),
    (100, "일백"), (1001, "일천일"), (9999, "구천구백구십구"), (10000, "일만"),
    ("1,000,000", "일백만"), (100000001, "일억일"), (100010001, "일억일만일"),
    ("12,345,678,901", "일백이십삼억사천오백육십칠만팔천구백일"),
    (10**12, "일조"), (10**16, "일경"), (10**20, "일해"), (10**23, "일천해"),
])
def test_won(value, words):
    assert k.amount_words(value) == f"금 {words}원정"
    assert k.amount_words(value, ilgeum=True) == f"일금 {words} 원정"


@pytest.mark.parametrize("bad", ["1,00", "1.0", "-1", "1 000", "1,000,", "", 10**24, True])
def test_invalid_amount(bad):
    with pytest.raises(ValueError):
        k.amount_words(bad)


@pytest.mark.parametrize(("formatter", "raw", "formatted"), [
    (k.resident_number, "000229 3000000", "000229-3000000"),
    (k.corporate_number, "1234567000001", "123456-7000001"),
    (k.business_number, "0001200009", "000-12-00009"),
    (k.mobile_phone, "01000001234", "010-0000-1234"), (k.mobile_phone, "0111234567", "011-123-4567"),
    (k.landline, "021234567", "02-123-4567"), (k.landline, "0212345678", "02-1234-5678"),
    (k.landline, "0312345678", "031-234-5678"), (k.landline, "07012345678", "070-1234-5678"),
    (k.postal_code, " 01234 ", "01234"),
])
def test_identifiers_preserve_leading_zeroes(formatter, raw, formatted):
    assert formatter(raw) == formatted
    assert formatter(formatted) == formatted


@pytest.mark.parametrize("code", "031 032 033 041 042 043 044 051 052 053 054 055 061 062 063 064".split())
def test_regional_area_codes(code):
    assert k.landline(code + "12345678") == code + "-1234-5678"


@pytest.mark.parametrize("prefix", ["011", "016", "017", "018", "019"])
def test_legacy_mobile_exchange_lengths(prefix):
    for exchange in ("123", "1234"):
        assert k.mobile_phone(prefix + exchange + "5678") == f"{prefix}-{exchange}-5678"


@pytest.mark.parametrize(("fn", "value"), [
    (k.mobile_phone, "0101234567"), (k.mobile_phone, "01212345678"), (k.mobile_phone, "0101234567x"),
    (k.landline, "032123456"), (k.landline, "09912345678"), (k.landline, "02123456789"),
    (k.business_number, "123456789"), (k.business_number, "12345678901"),
    (k.resident_number, "123456"), (k.corporate_number, "ab12345678901"),
    (k.postal_code, "1234"), (k.postal_code, "123456"), (k.postal_code, "12-345"),
    (k.postal_code, 12345), (k.mobile_phone, 1012345678),
])
def test_invalid_identifiers(fn, value):
    with pytest.raises(ValueError):
        fn(value)


@pytest.mark.parametrize("value", ["2024-02-29", "20240229", "2024/2/29", "2024. 2. 29.",
                                   "2024년 2월 29일", date(2024, 2, 29), "오늘"])
def test_dates(value):
    assert k.split_date(value, today=date(2024, 2, 29)) == ("2024", "2", "29")
    assert k.format_date(value, today=date(2024, 2, 29)) == "2024. 2. 29."


@pytest.mark.parametrize("value", ["20230229", "2024/13/01", "2026.0.0.", "24-2-1", "2024/2-3", ""])
def test_invalid_dates(value):
    with pytest.raises(ValueError):
        k.format_date(value)


def test_today_and_cli(capsys):
    today = date.today()
    assert k.format_date("오늘") == f"{today.year}. {today.month}. {today.day}."
    assert cli.main(["kformat", "amount", "1,000,000"]) == 0
    assert capsys.readouterr().out.strip() == "금 일백만원정"
