"""Remove direct identifiers before any text leaves the machine.

shortcut: regex only, so names and street addresses are NOT removed; add a
named-entity recogniser if invoices from private persons are in scope.
"""
import re

from .schema import JournalEntry

IBAN_LENGTHS = {
    "AT": 20, "BE": 16, "BG": 22, "CH": 21, "CY": 28, "CZ": 24, "DE": 22,
    "DK": 18, "EE": 20, "ES": 24, "FI": 18, "FR": 27, "GB": 22, "GR": 27,
    "HR": 21, "HU": 28, "IE": 22, "IT": 27, "LT": 20, "LU": 20, "LV": 21,
    "MT": 31, "NL": 18, "NO": 15, "PL": 28, "PT": 25, "RO": 24, "SE": 24,
    "SI": 19, "SK": 24,
}
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
IBAN_START = re.compile(r"\b[A-Z]{2}\d{2}(?=[\s-]*[A-Z0-9])", re.IGNORECASE)
LABELLED_IBAN = re.compile(
    r"(\b(?i:IBAN)\b(?i:\s*(?:no|number|is)\b)?[\s:.(]*)"
    r"(?:[A-Z]{2}\d{2}(?:[ -]?[A-Z0-9]{4}){2,7}(?:[ -]?[A-Z0-9]{1,3}\b)?"
    # In lower case the later groups need a digit, or the words after the IBAN would match too.
    r"|[a-z]{2}\d{2}[ -]?[a-z0-9]{4}(?:[ -]?(?=[a-z]*\d)[a-z0-9]{4}){1,6}(?:[ -]?(?=[a-z]*\d)[a-z0-9]{1,3}\b)?)"
)
LABELLED_TAX_ID = re.compile(
    r"(\b(?:VAT|Tax|TIN|EIN|OIB|UID|USt)[\w-]*(?P<id>[ .]{1,3}(?:ID(?:entification)?|No|number|reg(?:istration)?)\b)*[.:# ]+)"
    r"(?!\d{4}-\d\d-\d\d\b)"
    # Digits split by spaces or dots only count after "ID", "No": otherwise "VAT 12400.08" is an amount.
    r"(?(id)[A-Z]{0,4}[ -]?\d(?:[\dA-Z-]{6,}|(?:[ .-]?\d){6,}[A-Z]?)|[A-Z]{0,3}[ ]?\d[\dA-Z-]{6,})"
    r"(?![\dA-Z-]|[.,]\d|%)",
    re.IGNORECASE,
)
EU_VAT_ID = re.compile(
    r"\b(?:ATU|BE|BG|CY|CZ|DE|DK|EE|EL|ES|FI|FR|GB|HR|HU|IE|IT|LT|LU|LV|MT|NL|PL|PT|RO|SE|SI|SK)"
    r"\d{7,12}(?:B\d{2}|[A-Z]{1,2})?\b"
)
# A date or amount after the number is not part of it: "Tel. 01 555 0142. 15 May 2026".
_PHONE_CHAR = (
    r"(?:(?![ .]+(?:\d{4}-\d\d-\d\d\b|\d\d?[./] ?\d\d?[./] ?\d{4}\b"
    r"|\d\d?(?:st|nd|rd|th|\.)? (?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)"
    r"|\d[\d.,]* ?(?:EUR|USD|GBP|CHF|[€$£])))[\d ()/.-])"
)
PHONE = re.compile(
    r"(\b(?:Tel|Phone|Mob|Fax)[a-z]*(?:[ ](?:no|number))?[.:\s]+)"
    # Not a date or an amount: "Telephone 2026-05-09", "Telephone 1234.50 EUR".
    r"(?!\d{4}-\d\d-\d\d\b|\d\d?[./]\d\d?[./]\d{4}\b|\d+\.\d{2}\b(?![ /.-]*\d)|\d[\d.]*,\d{2}\b)"
    rf"\+?[\d(]{_PHONE_CHAR}{{5,}}\d|\+\d{_PHONE_CHAR}{{7,}}\d",
    re.IGNORECASE,
)


def iban_ok(value: str) -> bool:
    """ISO 13616 mod-97 check."""
    if len(value) != IBAN_LENGTHS.get(value[:2]):
        return False
    return int("".join(str(int(c, 36)) for c in value[4:] + value[:4])) % 97 == 1


def _redact_ibans(text: str) -> str:
    out, pos = [], 0
    for m in IBAN_START.finditer(text):
        if m.start() < pos:
            continue
        # Take exactly the country's length, skipping spaces, line breaks and dashes, then check it.
        need, end, compact = IBAN_LENGTHS.get(m.group()[:2].upper(), 0), m.start(), ""
        while end < len(text) and len(compact) < need and re.match(r"[A-Za-z0-9\s-]", text[end]):
            compact += text[end].strip(" \t\r\n-").upper()
            end += 1
        if iban_ok(compact):
            out += [text[pos:m.start()], "[IBAN]"]
            pos = end
    # A mistyped IBAN is still private: the label is enough.
    return LABELLED_IBAN.sub(r"\1[IBAN]", "".join(out) + text[pos:])


def redact(text: str) -> str:
    text = re.sub(r"[\u00a0\u2007\u202f]", " ", text)  # no-break spaces, common in PDF text
    text = EMAIL.sub("[EMAIL]", text)
    text = _redact_ibans(text)
    text = LABELLED_TAX_ID.sub(r"\1[TAX_ID]", text)
    text = EU_VAT_ID.sub("[TAX_ID]", text)
    return PHONE.sub(lambda m: (m.group(1) or "") + "[PHONE]", text)


def redact_entry(entry: JournalEntry) -> str:
    """Entry as JSON. A reviewer may have typed an identifier into the free-text fields."""
    clean = {"supplier": redact(entry.supplier), "invoice_number": redact(entry.invoice_number)}
    return entry.model_copy(update=clean).model_dump_json()
