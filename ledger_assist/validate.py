"""Deterministic checks. They flag an entry; they never repair it."""
import re
from decimal import Decimal

from .schema import ACCOUNTS, PAYABLES_ACCOUNT, VAT_ACCOUNT, VAT_RATES, JournalEntry

CENT = Decimal("0.01")
# Cases this example cannot book. A plain 0% entry would otherwise look correct.
UNSUPPORTED = re.compile(r"reverse[ -]charge|credit note|\b(?:USD|GBP|CHF)\b|[$£]", re.IGNORECASE)


def _amounts(text: str) -> set[str]:
    """Digits of every amount, so 1,234.50 and 1.234,50 compare equal."""
    return {re.sub(r"\D", "", m) for m in re.findall(r"\d[\d.,]*[.,]\d{2}\b", text)}


def _rates(text: str) -> set[Decimal]:
    return {Decimal(m.replace(",", ".")) for m in re.findall(r"(\d{1,3}(?:[.,]\d+)?)\s*%", text)}


def validate(entry: JournalEntry, invoice_text: str) -> list[str]:
    flags = []
    debit = sum(line.debit for line in entry.lines)
    credit = sum(line.credit for line in entry.lines)
    if debit != credit:
        flags.append(f"debit {debit} != credit {credit}")
    if entry.net + entry.vat != entry.gross:
        flags.append(f"net {entry.net} + VAT {entry.vat} != gross {entry.gross}")
    if entry.vat_rate not in VAT_RATES:
        flags.append(f"unknown VAT rate {entry.vat_rate}")
    if abs(entry.net * entry.vat_rate / 100 - entry.vat) > CENT:
        flags.append(f"VAT {entry.vat} is not {entry.vat_rate}% of {entry.net}")
    for line in entry.lines:
        if line.account not in ACCOUNTS:
            flags.append(f"unknown account {line.account}")
        if (line.debit > 0) == (line.credit > 0):
            flags.append(f"account {line.account} needs either a debit or a credit")
        elif (line.credit > 0) != (line.account == PAYABLES_ACCOUNT):
            flags.append(f"account {line.account} is on the wrong side")
    if sum(x.debit - x.credit for x in entry.lines if x.account == VAT_ACCOUNT) != entry.vat:
        flags.append(f"account {VAT_ACCOUNT} does not carry the VAT amount")
    if sum(x.credit - x.debit for x in entry.lines if x.account == PAYABLES_ACCOUNT) != entry.gross:
        flags.append(f"account {PAYABLES_ACCOUNT} does not carry the gross amount")
    if entry.currency != "EUR":
        flags.append(f"currency {entry.currency} is not supported")
    if m := UNSUPPORTED.search(invoice_text):
        flags.append(f"invoice mentions '{m.group()}', book it by hand")
    rates = _rates(invoice_text)
    if rates and entry.vat_rate not in rates:
        flags.append(f"VAT rate {entry.vat_rate}% is not on the invoice")
    number = entry.invoice_number.strip()
    if not number or "[" in number or number not in invoice_text:
        flags.append(f"invoice number {number!r} is not on the invoice")
    seen = _amounts(invoice_text)
    for name in ("net", "vat", "gross"):
        value = getattr(entry, name)
        if value and re.sub(r"\D", "", f"{value:.2f}") not in seen:
            flags.append(f"{name} {value} is not on the invoice")
    return flags
