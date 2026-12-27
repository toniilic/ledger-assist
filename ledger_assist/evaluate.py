"""Score a chain against gold entries."""
from collections import Counter

from langchain_core.exceptions import OutputParserException
from langchain_core.runnables import Runnable

from .schema import JournalEntry
from .validate import validate


def accounts(entry: JournalEntry) -> Counter:
    return Counter((x.account, "debit" if x.debit else "credit") for x in entry.lines)


def postings(entry: JournalEntry) -> Counter:
    return Counter((x.account, x.debit, x.credit) for x in entry.lines)


HEADER = ("supplier", "invoice_number", "invoice_date", "currency")


def evaluate(chain: Runnable, rows: list[dict]) -> dict:
    """Unparseable replies count as wrong. Network and auth errors are raised."""
    score = Counter(n=len(rows), exact_accounts=0, exact_postings=0, exact_header=0, flagged=0, wrong_but_unflagged=0, unparseable=0)
    misses = []
    for row in rows:
        gold = JournalEntry.model_validate(row["gold"])
        try:
            got = chain.invoke(row["text"])
        except OutputParserException:
            score["unparseable"] += 1
            misses.append(f"{row['id']}: unparseable reply")
            continue
        flagged = bool(validate(got, row["text"]))
        same = postings(got) == postings(gold)
        header = [f for f in HEADER if getattr(got, f) != getattr(gold, f)]
        score["flagged"] += flagged
        score["exact_postings"] += same
        score["exact_header"] += not header
        score["wrong_but_unflagged"] += (not same or bool(header)) and not flagged
        if header:
            misses.append(f"{row['id']}: wrong {', '.join(header)}")
        if accounts(got) == accounts(gold):
            score["exact_accounts"] += 1
        else:
            misses.append(f"{row['id']}: got {sorted(accounts(got))}, want {sorted(accounts(gold))}")
    return {**score, "misses": misses}
