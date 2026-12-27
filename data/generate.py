"""Write synthetic invoices with gold entries: python data/generate.py

Every company, tax id, phone and IBAN is invented. The held-out set uses item
descriptions that never appear in the training set.
"""
import json
import random
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

# account: (VAT rate, min net, max net, training items, held-out items)
CATALOGUE = {
    "0320": (25, 1000, 3200, ["Laptop 14 inch, 1 pc", "Desktop workstation, 1 pc"], ["Rack server, 1 pc"]),
    "4010": (25, 15, 300, ["Copy paper A4, 20 reams", "Pens and folders"], ["Toner cartridges, black"]),
    "4070": (25, 60, 900, ["Label printer, 1 pc", "Desk lamp, 1 pc"], ["Computer monitor 24 inch, 1 pc"]),
    "4100": (13, 40, 900, ["Electricity supply, office", "Water supply, quarter"], ["District heating, monthly charge"]),
    "4120": (25, 20, 250, ["Mobile phone plan, 4 lines", "Office fibre internet"], ["SIP trunk and call minutes"]),
    "4150": (25, 10, 600, ["Accounting software, monthly licence", "Web hosting, 12 months"], ["Password manager, 8 seats"]),
    "4200": (25, 400, 2500, ["Office lease, monthly", "Storage unit rent"], ["Hire of ground floor premises, March"]),
    "4300": (25, 30, 200, ["Diesel, 48 litres", "Petrol 95, 35 litres"], ["Forecourt purchase, unleaded, delivery van"]),
    "4400": (25, 150, 3000, ["Contract review by attorney", "Tax advisory, 6 hours"], ["Notary services, company resolution"]),
    "4500": (25, 80, 2000, ["Online ad campaign, May", "Printed flyers, 2,000 pcs"], ["Sponsorship banner at local fair"]),
    "4600": (13, 70, 900, ["Hotel, 2 nights, business trip", "Conference accommodation"], ["Guest house stay, client visit"]),
}
NAMES = ["Fictiva", "Exemplar", "Placeholder", "Imaginary Oak", "Sampleton", "Nowhere Bay", "Mockingbird Test"]


def fake_iban(rng: random.Random) -> str:
    # Bank code 0000000 marks these as invented; only the checksum is real.
    bban = "0000000" + f"{rng.randrange(10**10):010d}"
    check = 98 - int(bban + str(int("H", 36)) + str(int("R", 36)) + "00") % 97
    raw = f"HR{check:02d}{bban}"
    return " ".join(raw[i:i + 4] for i in range(0, len(raw), 4))


def invoice(rng: random.Random, i: int, held_out: bool) -> dict:
    account = list(CATALOGUE)[i % len(CATALOGUE)]
    rate, low, high, train, test = CATALOGUE[account]
    if rng.random() < 0.1:
        rate = 0
    item = rng.choice(test if held_out else train)
    net = Decimal(rng.randrange(low * 100, high * 100)).scaleb(-2)
    vat = (net * rate / 100).quantize(Decimal("0.01"), ROUND_HALF_UP)
    gross = net + vat
    supplier = f"{rng.choice(NAMES)} {rng.choice(['Trading', 'Services', 'Group'])} Ltd (synthetic)"
    number = f"{rng.choice(['INV', 'R', 'F'])}-2026-{rng.randrange(1, 9999):04d}"
    day = date(2026, 1, 1) + timedelta(days=rng.randrange(360))
    comma = rng.random() < 0.5  # half the invoices print 1.234,50

    def money(x: Decimal) -> str:
        s = f"{x:,.2f}"
        return s.translate(str.maketrans(",.", ".,")) if comma else s

    contact = f"Phone: +385 1 555 {rng.randrange(10000):04d}   billing{i}@example.com"
    ids = f"VAT ID: HR{rng.randrange(10**11):011d}\nIBAN: {fake_iban(rng)}"
    totals = f"Net {money(net)} EUR\nVAT {rate}% {money(vat)} EUR\nTotal due {money(gross)} EUR"
    if rng.random() < 0.5:
        text = f"INVOICE {number}\n{supplier}\n{contact}\nDate: {day}\n\n{item}\n\n{totals}\n\n{ids}\n"
    else:
        text = f"{supplier}\n{ids}\n\nInvoice no. {number}, issued {day:%d %B %Y}\nFor: {item}\n{totals}\nQuestions? {contact}\n"
    lines = [{"account": account, "debit": str(net), "credit": "0.00"}]
    if vat:
        lines.append({"account": "1400", "debit": str(vat), "credit": "0.00"})
    lines.append({"account": "2200", "debit": "0.00", "credit": str(gross)})
    gold = {"supplier": supplier, "invoice_number": number, "invoice_date": str(day), "currency": "EUR",
            "net": str(net), "vat_rate": str(rate), "vat": str(vat), "gross": str(gross), "lines": lines}
    return {"id": f"{'test' if held_out else 'train'}-{i:03d}", "text": text, "gold": gold}


if __name__ == "__main__":
    here = Path(__file__).parent
    for name, count, seed in (("train", 66, 1), ("test", 20, 2)):
        rng = random.Random(seed)
        rows = [invoice(rng, i, name == "test") for i in range(count)]
        with (here / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        if name == "test":
            (here / "sample_invoice.txt").write_text(rows[0]["text"], encoding="utf-8", newline="\n")
        print(f"{name}.jsonl: {count} invoices")
