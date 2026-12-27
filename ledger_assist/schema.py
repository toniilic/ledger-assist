"""Data shapes and the synthetic chart of accounts."""
from datetime import date
from decimal import Decimal
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

VAT_ACCOUNT = "1400"
PAYABLES_ACCOUNT = "2200"

# Invented for this example. Replace with the client's own chart.
ACCOUNTS = {
    "0320": "Computer equipment, unit price 1,000 or more (fixed asset)",
    "1400": "Input VAT receivable",
    "2200": "Trade payables, suppliers",
    "4010": "Office supplies",
    "4070": "Small equipment, unit price under 1,000",
    "4100": "Electricity, water and heating",
    "4120": "Telephone and internet",
    "4150": "Software subscriptions and hosting",
    "4200": "Rent of premises",
    "4300": "Vehicle fuel",
    "4400": "Legal and advisory fees",
    "4500": "Advertising and marketing",
    "4600": "Travel and accommodation",
}
VAT_RATES = {Decimal(r) for r in ("0", "5", "13", "25")}

Money = Annotated[Decimal, Field(ge=0, max_digits=14, decimal_places=2)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class JournalLine(Strict):
    account: str
    debit: Money = Decimal("0.00")
    credit: Money = Decimal("0.00")


class JournalEntry(Strict):
    supplier: str
    invoice_number: str
    invoice_date: date
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    net: Money
    vat_rate: Decimal = Field(ge=0, le=100)
    vat: Money
    gross: Money
    lines: list[JournalLine] = Field(min_length=2)
