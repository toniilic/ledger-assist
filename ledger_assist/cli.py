"""python -m ledger_assist <command>"""
import argparse
import json
from pathlib import Path

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import FakeListChatModel

from .chain import build_chain, llm_from_env
from .evaluate import evaluate
from .redact import redact
from .store import Store
from .triage import TRIAGE_PROMPT, Triage, TriageStore


def shown(value) -> str:
    """Model output and file contents must not reach the terminal as control codes."""
    text = str(value)
    return text if text.isprintable() else repr(text)


def read_rows(path: str) -> list[dict]:
    text = Path(path).read_text(encoding="utf-8-sig")  # Windows tools may write a BOM
    if path.endswith(".jsonl"):
        return [json.loads(line) for line in text.split("\n") if line.strip()]
    return [{"id": Path(path).stem, "text": text}]


def get_llm(fake: bool, rows: list[dict]):
    if not fake:
        return llm_from_env()
    if not rows or any("gold" not in r for r in rows):
        raise SystemExit("--fake replays gold answers, so it needs a .jsonl file with a gold field.")
    print("FAKE MODEL: replays the gold answers. This tests the plumbing, not a model.")
    return FakeListChatModel(responses=[json.dumps(r["gold"]) for r in rows])


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="ledger_assist")
    p.add_argument("--db", default="review.db")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, text in (("suggest", "queue suggestions for review"), ("eval", "score against gold entries"),
                       ("triage", "sort client messages and queue draft replies; nothing is sent")):
        s = sub.add_parser(name, help=text)
        s.add_argument("file", help=".jsonl, or .txt with one document")
        s.add_argument("--limit", type=int)
        if name != "triage":
            s.add_argument("--examples", type=int, default=0, metavar="N", help="put N approved entries from --db in the prompt")
        s.add_argument("--fake", action="store_true", help="offline, replays gold answers")
    queue = argparse.ArgumentParser(add_help=False)
    queue.add_argument("--messages", action="store_true", help="use the triage queue instead of the invoice queue")
    sub.add_parser("list", help="show pending entries", parents=[queue])
    for name in ("approve", "correct", "reject"):
        s = sub.add_parser(name, parents=[queue])
        s.add_argument("id", type=int)
        if name == "correct":
            s.add_argument("entry", help="JSON file with the corrected entry")
        if name != "reject":
            s.add_argument("--force", action="store_true", help="accept despite flags")
    s = sub.add_parser("export", help="write fine-tuning JSONL", parents=[queue])
    s.add_argument("out")
    s.add_argument("--gold", help="convert a synthetic gold .jsonl instead of the review queue")
    a = p.parse_args(argv)
    store_type = TriageStore if a.cmd == "triage" or getattr(a, "messages", False) else Store

    if a.cmd in ("suggest", "eval", "triage"):
        rows = read_rows(a.file)[: a.limit]
        if a.cmd == "eval" and any("gold" not in r for r in rows):
            raise SystemExit("eval needs a .jsonl file with a gold field.")
        count = getattr(a, "examples", 0)
        # An invoice must not be its own example: that would leak the answer into the score.
        examples = Store(a.db).examples(count, {redact(r["text"]) for r in rows}) if count > 0 else []
        if len(examples) < count:
            print(f"only {len(examples)} approved examples available")
        kind = (TRIAGE_PROMPT, Triage) if a.cmd == "triage" else ()
        chain = build_chain(get_llm(a.fake, rows), examples, *kind)
        if a.cmd == "eval":
            print(json.dumps(evaluate(chain, rows), indent=2))
            return
        store = store_type(a.db)
        for r in rows:
            try:
                entry = chain.invoke(r["text"])
            except OutputParserException:
                print(f"{shown(r['id'])}: unparseable reply, handle it by hand")
                continue
            entry_id, flags = store.add(r["id"], r["text"], entry)
            print(f"#{entry_id} {shown(r['id'])}: {'FLAGGED ' + '; '.join(map(shown, flags)) if flags else 'checks passed'}")
    elif a.cmd == "list":
        for r in store_type(a.db).rows("pending"):
            e = store_type.schema.model_validate_json(r["entry"])
            if a.messages:
                print(f"#{r['id']} {shown(r['source'])} {e.category}  due {e.due_date or '-'}")
                print(f"    missing: {e.missing_items}\n    draft, not sent: {e.draft_reply!r}")
            else:
                print(f"#{r['id']} {e.supplier!r} {e.invoice_number!r} {e.gross} {e.currency}")
                for x in e.lines:
                    print(f"    {shown(x.account)}  debit {x.debit:>10}  credit {x.credit:>10}")
            for flag in json.loads(r["flags"]):
                print(f"    ! {shown(flag)}")
    elif a.cmd == "export":
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        if a.gold:
            lines = [store_type.to_chat(redact(r["text"]), store_type.schema.model_validate(r["gold"])) for r in read_rows(a.gold)]
            Path(a.out).write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
            count = len(lines)
        else:
            count = store_type(a.db).export(a.out)
        print(f"{count} examples written to {a.out}")
    else:
        status = {"approve": "approved", "correct": "corrected", "reject": "rejected"}[a.cmd]
        try:
            fixed = store_type.schema.model_validate_json(Path(a.entry).read_text(encoding="utf-8-sig")) if a.cmd == "correct" else None
            store_type(a.db).decide(a.id, status, fixed, getattr(a, "force", False))
        except ValueError as err:
            raise SystemExit(f"error: {shown(err)}")
        print(f"#{a.id} {status}")
