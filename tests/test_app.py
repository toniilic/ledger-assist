import json
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda

from ledger_assist.chain import build_chain, build_messages, llm_from_env
from ledger_assist.cli import main, read_rows
from ledger_assist.evaluate import evaluate
from ledger_assist.redact import iban_ok, redact
from ledger_assist.schema import JournalEntry
from ledger_assist.store import Store, to_chat
from ledger_assist.triage import Triage, check
from ledger_assist.validate import validate

DATA = Path(__file__).parent.parent / "data"
ROWS = [json.loads(x) for x in (DATA / "test.jsonl").read_text(encoding="utf-8").splitlines()]
TRAIN = [json.loads(x) for x in (DATA / "train.jsonl").read_text(encoding="utf-8").splitlines()]


def with_vat():
    row = next(r for r in ROWS if len(r["gold"]["lines"]) == 3)
    return json.loads(json.dumps(row))


def test_iban_checksum():
    assert iban_ok("GB82WEST12345698765432")
    assert not iban_ok("GB82WEST12345698765433")


@pytest.mark.parametrize("text, expected", [
    ("write to a.b+c@mail.example.com now", "write to [EMAIL] now"),
    ("pay GB82 WEST 1234 5698 7654 32 BIC ABCD", "pay [IBAN] BIC ABCD"),
    ("pay DE89370400440532013000.", "pay [IBAN]."),
    ("IBAN: GB82 WEST 1234 5698 7654 33", "IBAN: [IBAN]"),
    ("VAT ID: HR12345678901", "VAT ID: [TAX_ID]"),
    ("our id DE123456789 applies", "our id [TAX_ID] applies"),
    ("Tel. 01 555 0199", "Tel. [PHONE]"),
    ("call +385 1 555 0199 today", "call [PHONE] today"),
    ("VAT No: GB 123 4567 89", "VAT No: [TAX_ID]"),
    ("VAT ID: CHE-123.456.789", "VAT ID: [TAX_ID]"),
    ("Tel. 01.55.50.19.99", "Tel. [PHONE]"),
    ("Mobile no. 091 555 0199", "Mobile no. [PHONE]"),
    ("Phone number: 01 555 0199", "Phone number: [PHONE]"),
    ("iban: gb82 west 1234 5698 7654 32", "iban: [IBAN]"),
    ("pay GB82-WEST-1234-5698-7654-32 now", "pay [IBAN] now"),
    ("pay GB82 WEST 1234\n5698 7654 32\nDate", "pay [IBAN]\nDate"),
    ("iban: gb82 west 1234 5698 7654 33 is wrong", "iban: [IBAN] is wrong"),
    ("IBAN No. GB82 WEST 1234 5698 7654 33", "IBAN No. [IBAN]"),
    ("IBAN\nGB82 WEST 1234 5698 7654 33", "IBAN\n[IBAN]"),
    ("Tel.\n01 555 0142", "Tel.\n[PHONE]"),
    ("Tel. 01 555 0142. 15 May 2026", "Tel. [PHONE]. 15 May 2026"),
    ("Tel. 01 555 0142 2026-05-15", "Tel. [PHONE] 2026-05-15"),
    ("Tel. 01 555 0142 312.50 EUR", "Tel. [PHONE] 312.50 EUR"),
    ("pay GB82\u00a0WEST\u00a01234\u00a05698\u00a07654\u00a032", "pay [IBAN]"),
])
def test_redaction(text, expected):
    assert redact(text) == expected


@pytest.mark.parametrize("text", [
    "VAT 25% 1,234.50 EUR", "VAT 25% 1234567.50 EUR", "INVOICE INV-2026-0042", "Date: 2026-03-14", "Total due 1.234,50 EUR",
    "VAT 12345678.50 EUR", "VAT 12400.08 EUR", "Telephone 2026-05-09", "Telephone 1234.50 EUR", "Telephone 123.456,50 EUR",
])
def test_redaction_keeps_accounting_facts(text):
    assert redact(text) == text


def test_model_never_sees_identifiers():
    for row in ROWS + TRAIN:
        sent = build_messages(row["text"])[1].content
        assert all(tag in sent for tag in ("[EMAIL]", "[IBAN]", "[TAX_ID]", "[PHONE]"))
        assert "example.com" not in sent and "+385" not in sent and "0000 000" not in sent


def test_gold_entries_pass_all_checks():
    for row in ROWS + TRAIN:
        assert validate(JournalEntry.model_validate(row["gold"]), row["text"]) == []


def test_held_out_items_are_not_in_training():
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location("generate", DATA / "generate.py")
    gen = module_from_spec(spec)
    spec.loader.exec_module(gen)
    train_text = "".join(r["text"] for r in TRAIN)
    assert not any(item in train_text for entry in gen.CATALOGUE.values() for item in entry[4])


@pytest.mark.parametrize("change, flag", [
    (lambda e: e["lines"][0].update(debit="1.00"), "debit"),
    (lambda e: e["lines"][0].update(account="9999"), "unknown account 9999"),
    (lambda e: e.update(vat_rate="5"), "is not 5% of"),
    (lambda e: e.update(vat_rate="24"), "unknown VAT rate"),
    (lambda e: e.update(gross="1.00"), "!= gross"),
    (lambda e: e.update(net="7.77"), "net 7.77 is not on the invoice"),
    (lambda e: e["lines"][1].update(account="4010"), "does not carry the VAT"),
    (lambda e: e.update(invoice_number="X-1"), "invoice number 'X-1' is not on the invoice"),
    (lambda e: e.update(currency="USD"), "currency USD"),
    (lambda e: e["lines"].extend([{"account": "4010", "debit": "5"}, {"account": "4070", "credit": "5"}]), "4070 is on the wrong side"),
])
def test_validator_flags(change, flag):
    row = with_vat()
    change(row["gold"])
    assert flag in "; ".join(validate(JournalEntry.model_validate(row["gold"]), row["text"]))


def test_chain_parses_fake_model_reply():
    row = with_vat()
    entry = build_chain(FakeListChatModel(responses=[f"```json\n{json.dumps(row['gold'])}\n```"])).invoke(row["text"])
    assert entry.gross == Decimal(row["gold"]["gross"])


def test_eval_counts_wrong_and_unparseable():
    rows = [json.loads(json.dumps(ROWS[1])) for _ in range(3)]
    wrong = json.loads(json.dumps(rows[1]["gold"]))
    wrong["lines"][0]["account"] = "4600"
    llm = FakeListChatModel(responses=[json.dumps(rows[0]["gold"]), json.dumps(wrong), "sorry, no"])
    result = evaluate(build_chain(llm), rows)
    assert (result["n"], result["exact_accounts"], result["unparseable"], result["wrong_but_unflagged"]) == (3, 1, 1, 1)


def test_review_and_export(tmp_path, capsys):
    row = with_vat()
    bad = json.loads(json.dumps(row))
    bad["gold"]["lines"][0]["account"] = "9999"
    source, fixed, out = tmp_path / "in.jsonl", tmp_path / "fixed.json", tmp_path / "ft.jsonl"
    source.write_text("\n".join(json.dumps(r) for r in (row, bad, row, row)), encoding="utf-8")
    fixed.write_text(json.dumps(row["gold"]), encoding="utf-8")
    run = lambda *args: main(["--db", str(tmp_path / "r.db"), *map(str, args)])

    run("suggest", source, "--fake")
    assert "FLAGGED unknown account 9999" in capsys.readouterr().out
    run("approve", 1)
    with pytest.raises(SystemExit, match="flagged"):
        run("approve", 2)
    run("correct", 2, fixed)
    run("reject", 3)
    with pytest.raises(SystemExit, match="already approved"):
        run("reject", 1)
    run("export", out)

    examples = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert len(examples) == 2  # not the rejected one, not the pending one
    for ex in examples:
        assert [m["role"] for m in ex["messages"]] == ["system", "user", "assistant"]
        assert "[IBAN]" in ex["messages"][1]["content"]
        JournalEntry.model_validate_json(ex["messages"][2]["content"])


def test_ignored_vat_is_flagged():
    row = with_vat()
    gross = row["gold"]["gross"]
    row["gold"].update(net=gross, vat="0.00", vat_rate="0", lines=[
        {"account": "4010", "debit": gross}, {"account": "2200", "credit": gross}])
    assert validate(JournalEntry.model_validate(row["gold"]), row["text"]) == ["VAT rate 0% is not on the invoice"]


def test_reverse_charge_is_flagged():
    row = next(r for r in ROWS if r["gold"]["vat_rate"] == "0")
    flags = validate(JournalEntry.model_validate(row["gold"]), row["text"] + "Reverse charge applies\n")
    assert flags == ["invoice mentions 'Reverse charge', book it by hand"]


@pytest.mark.parametrize("field", ["net", "vat_rate"])
def test_absurd_numbers_are_unparseable(field):
    row = with_vat()
    row["gold"][field] = "1e999999"
    with pytest.raises(OutputParserException):
        build_chain(FakeListChatModel(responses=[json.dumps(row["gold"])])).invoke(row["text"])


def test_export_redacts_the_entry_too():
    row = with_vat()
    row["gold"]["supplier"] = "Fictiva Ltd, IBAN GB82 WEST 1234 5698 7654 32, a@example.com"
    answer = to_chat(redact(row["text"]), JournalEntry.model_validate(row["gold"]))["messages"][2]["content"]
    assert json.loads(answer)["supplier"] == "Fictiva Ltd, IBAN [IBAN], [EMAIL]"


def test_few_shot_examples(tmp_path):
    store = Store(str(tmp_path / "r.db"))
    for row in TRAIN[:4]:
        store.add(row["id"], row["text"], JournalEntry.model_validate(row["gold"]))
    for entry_id in (1, 2, 3):  # 4 stays pending
        store.decide(entry_id, "approved")
    # Newest first, without the invoice being processed (3).
    examples = store.examples(5, {redact(TRAIN[2]["text"])})
    assert [e.invoice_number for _, e in examples] == [TRAIN[i]["gold"]["invoice_number"] for i in (1, 0)]
    sent = []
    llm = RunnableLambda(lambda m: sent.extend(m) or json.dumps(ROWS[0]["gold"]))
    build_chain(llm, examples[:1]).invoke(ROWS[0]["text"])
    assert [m.type for m in sent] == ["system", "human", "ai", "human"]
    assert JournalEntry.model_validate_json(sent[2].content) == examples[0][1]
    assert sent[3].content == redact(ROWS[0]["text"])


def test_eval_with_examples_from_cli(tmp_path, capsys):
    run = lambda *args: main(["--db", str(tmp_path / "r.db"), *map(str, args)])
    run("suggest", DATA / "train.jsonl", "--limit", 1, "--fake")
    run("approve", 1)
    run("eval", DATA / "test.jsonl", "--limit", 2, "--fake", "--examples", 1)
    out = capsys.readouterr().out
    assert '"exact_postings": 2' in out and "only" not in out


@pytest.mark.parametrize("field, value", [
    ("supplier", "Someone Else Ltd"), ("invoice_date", "2020-01-01"), ("currency", "USD"), ("invoice_number", "2026"),
])
def test_eval_scores_the_header(field, value):
    row = with_vat()
    wrong = {**row["gold"], field: value}
    result = evaluate(build_chain(FakeListChatModel(responses=[json.dumps(wrong)])), [row])
    assert (result["exact_postings"], result["exact_header"]) == (1, 0)
    assert result["wrong_but_unflagged"] == 1 - result["flagged"]
    assert result["misses"] == [f"{row['id']}: wrong {field}"]


MESSAGES = [json.loads(x) for x in (DATA / "messages.jsonl").read_text(encoding="utf-8").splitlines()]


def test_gold_triage_passes_all_checks():
    for row in MESSAGES:
        assert check(Triage.model_validate(row["gold"]), redact(row["text"])) == []


@pytest.mark.parametrize("change, flag", [
    ({"due_date": "2026-05-16"}, "due date 2026-05-16 is not in the message"),
    ({"due_date": None}, "authority notice without a due date"),
    ({"draft_reply": "Send it by May 20, 2026."}, "date 2026-05-20 in the draft"),
    ({"draft_reply": "The fee is 250 EUR."}, "amount 250 EUR in the draft"),
    ({"missing_items": ["Payment of \u20ac1,200.50"]}, "1,200.50 in the draft"),
    ({"draft_reply": "Please pay to GB82 WEST 1234 5698 7654 32."}, "draft contains a link, IBAN"),
    ({"draft_reply": "Log in at https://example.com"}, "draft contains a link, IBAN"),
    ({"draft_reply": "Log in at example.com/pay"}, "draft contains a link, IBAN"),
    ({"draft_reply": "Send it by 20 May."}, "date 20 May in the draft"),
    ({"draft_reply": "Send it by May 20th."}, "date 20 May in the draft"),
    ({"draft_reply": "Send it by 20-05-2026."}, "date 2026-05-20 in the draft"),
    ({"draft_reply": "The fee is 20.0 EUR."}, "amount 20.0 EUR in the draft"),
    ({"draft_reply": "The fee is 9 200,00 EUR."}, "amount 9 200,00 EUR in the draft"),
])
def test_triage_flags_invented_facts(change, flag):
    row = MESSAGES[4]
    assert flag in "; ".join(check(Triage.model_validate({**row["gold"], **change}), row["text"]))


@pytest.mark.parametrize("written", ["2026-05-15", "15.05.2026", "15. 5. 2026.", "15/05/2026", "15th May 2026", "May 15, 2026",
                                     "15. May 2026", "15th of May 2026", "15-05-2026", "15-May-2026", "15 May\n2026", "2026-05-15T10:00"])
def test_triage_accepts_date_formats_and_equal_amounts(written):
    result = Triage(category="authority_notice", due_date="2026-05-15", missing_items=[], draft_reply="Due 2026-05-15: EUR 200.00.")
    assert check(result, f"Pay 200 EUR by {written}") == []


def test_triage_accepts_the_same_fact_written_differently():
    draft = lambda text: Triage(category="question", due_date=None, missing_items=[], draft_reply=text)
    assert check(draft("Page 3 may be missing. Due 15 May: 1850.00 EUR and 200.5 EUR."), "1 850 EUR and 200.50 EUR by 15 May 2026") == []
    assert "due date" in check(Triage(category="other", due_date="2026-05-15", missing_items=[], draft_reply="ok"), "15 Mayor 2026")[0]


def test_reads_bom_and_unicode_line_separator(tmp_path):
    path = tmp_path / "m.jsonl"
    path.write_text('\ufeff{"id": "1", "text": "a\u2028b"}\r\n', encoding="utf-8", newline="")
    assert read_rows(str(path)) == [{"id": "1", "text": "a\u2028b"}]


def test_triage_review_and_export(tmp_path, capsys):
    run = lambda *args: main(["--db", str(tmp_path / "r.db"), *map(str, args)])
    out = tmp_path / "ft.jsonl"
    run("triage", DATA / "messages.jsonl", "--fake")
    run("list", "--messages")
    assert "authority_notice  due 2026-05-15" in capsys.readouterr().out
    run("list")
    assert capsys.readouterr().out == ""  # the invoice queue is separate
    run("approve", 2, "--messages")
    run("reject", 1, "--messages")
    run("export", out, "--messages")
    (example,) = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert "[IBAN]" in example["messages"][1]["content"] and "GB82" not in str(example)
    assert Triage.model_validate_json(example["messages"][2]["content"]).category == "bank_statement"


def test_hosted_training_refuses_without_the_flag():
    script = DATA.parent / "finetune" / "fireworks_sft.py"
    for extra in ([], ["--i"]):  # an abbreviation is not consent
        result = subprocess.run([sys.executable, script, "out/train.jsonl", *extra], capture_output=True, text=True)
        assert result.returncode == 2 and "--i-may-upload-this-data" in result.stderr


@pytest.mark.parametrize("value, seconds", [("", 60), ("600", 600)])
def test_request_timeout_comes_from_the_environment(monkeypatch, value, seconds):
    for name in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
        monkeypatch.setenv(name, "http://localhost/v1")
    monkeypatch.setenv("LLM_TIMEOUT", value)
    assert llm_from_env().request_timeout == seconds


@pytest.mark.parametrize("label", ["VAT Reg. No.", "Tax identification number:", "VAT registration no", "Tax ID No."])
def test_redaction_long_tax_labels(label):
    assert "12345678901" not in redact(f"{label} 12345678901")


@pytest.mark.parametrize("link", ["see firma.hr/uplata", "see pay.example.xyz", "ftp://files/x"])
def test_link_flag_any_domain(link):
    result = Triage(category="other", due_date=None, missing_items=[], draft_reply=link)
    assert "draft contains a link, IBAN or contact detail" in check(result, "hello")


def test_list_escapes_control_characters(tmp_path, capsys):
    entry = {"supplier": "A", "invoice_number": "1", "invoice_date": "2026-01-01", "currency": "EUR",
             "net": "1.00", "vat_rate": "0", "vat": "0.00", "gross": "1.00",
             "lines": [{"account": "4010\x1b[2J", "debit": "1.00", "credit": "0.00"},
                       {"account": "2200", "debit": "0.00", "credit": "1.00"}]}
    db = str(tmp_path / "r.db")
    Store(db).add("s\x1b[2J", "A 1", JournalEntry.model_validate(entry))
    main(["--db", db, "list"])
    assert "\x1b" not in capsys.readouterr().out
