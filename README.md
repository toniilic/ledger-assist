# ledger-assist

A small example app: it reads the text of a supplier invoice and suggests a journal entry. A person reviews every suggestion. Approved and corrected entries become training data for fine-tuning. A second command sorts client messages and drafts replies, with the same review step.

It is code to learn from. It is **not accounting or tax advice**, and it is not ready for real books. All companies, invoices, tax ids and accounts in this repository are invented.

## How it works

```mermaid
flowchart LR
    A[Invoice text] --> B[Redact email, IBAN, tax id, phone]
    B --> C[LangChain prompt]
    C --> D[Model behind an OpenAI-compatible API]
    D --> E[Parse to JournalEntry]
    E --> F[Validator adds flags]
    F --> G[(Review queue, SQLite)]
    G --> H{Human review}
    H -->|approved or corrected| I[Fine-tuning JSONL]
    I --> J[LoRA training]
    J -.->|serve the new model| D
```

| Path | Purpose |
|---|---|
| `ledger_assist/schema.py` | Pydantic models, chart of accounts, VAT rates |
| `ledger_assist/redact.py` | Removes identifiers before the model call |
| `ledger_assist/chain.py` | LangChain pipeline and model settings |
| `ledger_assist/validate.py` | Fixed checks: debit = credit, VAT arithmetic, known accounts, amounts, VAT rate and invoice number present on the invoice |
| `ledger_assist/store.py` | Review queue and JSONL export |
| `ledger_assist/evaluate.py` | Accuracy on held-out invoices |
| `ledger_assist/triage.py` | Client messages: category, due date, missing items, draft reply, and their checks |
| `data/generate.py` | Synthetic invoices with gold entries |
| `data/messages.jsonl` | Six invented client messages with gold answers |
| `finetune/train_lora.py` | LoRA script for TRL and PEFT, not run on a GPU |
| `finetune/fireworks_sft.py` | Hosted LoRA training on Fireworks, not run by us |

## Quickstart, offline

Tested with Python 3.10 on Linux.

```bash
python3.10 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python -m pytest

python -m ledger_assist suggest data/train.jsonl --limit 3 --fake
python -m ledger_assist list
python -m ledger_assist approve 1
python -m ledger_assist reject 2
python -m ledger_assist export out/train.jsonl
```

`--fake` uses LangChain's fake chat model to replay the gold answers. It tests the pipeline without a network. An `eval --fake` score is always perfect and says nothing about a real model.

## Windows

`run.bat` creates the venv and installs the requirements on first run.

```bat
run.bat                                        rem offline demo
run.bat test                                   rem tests
run.bat suggest data\sample_invoice.txt       rem any CLI command; reads .env if present
```

## Client messages

```bash
python -m ledger_assist triage data/messages.jsonl --fake
python -m ledger_assist list --messages
python -m ledger_assist approve 1 --messages
python -m ledger_assist export out/triage.jsonl --messages
```

`triage` sorts a message into invoice, bank statement, payroll, question, authority notice or other. It also notes the due date, the missing items and a short draft reply. The app has no way to send the reply.

Messages are redacted before the model call and use their own review queue (`--messages`). The checks flag:

- a due date that is not written in the message,
- a date or an amount in the draft or the missing items that is not in the message,
- an authority notice without a due date,
- a link, IBAN, tax id, email address or phone number in the draft or the missing items.

They cannot tell whether the category is right, or whether the model picked the wrong one of two dates. They read English month names and take `03/04/2026` as 3 April. A due date written as "within 8 days" stays empty, so a person has to work it out. There is no `eval` for triage yet.

## With a real model

```bash
cp .env.example .env      # then fill in your key
set -a; source .env; set +a
python -m ledger_assist suggest data/sample_invoice.txt
python -m ledger_assist eval data/test.jsonl --limit 20
```

The endpoint, key and model name come from the environment, so the same code works with the DeepSeek API or with a model you serve through vLLM or llama.cpp. A request may take 60 seconds; set `LLM_TIMEOUT` higher for a model on a CPU.

To fix a suggestion, put the right entry in a JSON file and run `correct ID entry.json`. A flagged entry cannot be approved unless you add `--force`.

### Few-shot examples

`--examples N` puts the N newest approved or corrected entries from the review database in the prompt. Flagged entries are left out, and so is any invoice that is in the file being processed.

```bash
python -m ledger_assist eval data/test.jsonl                 # baseline
python -m ledger_assist eval data/test.jsonl --examples 5    # same file, with examples
```

Do not queue the test file for review: approved entries end up in the prompt and in the training export.

## Evaluation

`eval` reports:

- `exact_accounts`: the entry uses exactly the right accounts on the right sides. This is the main number.
- `exact_postings`: the amounts are right too.
- `exact_header`: supplier, invoice number, date and currency all match the gold entry exactly, including spelling.
- `flagged`: the validator found a problem.
- `wrong_but_unflagged`: the postings or the header are wrong and the validator saw nothing. Only the reviewer can catch these.
- `unparseable`: the reply was not a valid entry. It counts as wrong.

The held-out invoices use item descriptions that do not appear in the training set. They still come from the same generator, with two layouts, so they are much easier than real invoices.

### Measured results

One small local model, run on 2026-12-27 on the 20 easy synthetic invoices in `data/test.jsonl`. It is **not DeepSeek**, and there was **no training run**.

| Out of 20 | No examples | `--examples 5` |
|---|---|---|
| `exact_accounts` | 3 | 10 |
| `exact_postings` | 3 | 10 |
| `exact_header` | 3 | 19 |
| `flagged` | 6 | 1 |
| `wrong_but_unflagged` | 12 | 8 |
| `unparseable` | 1 | 1 |
| Time for the whole command | 105 s | 88 s |

| | |
|---|---|
| Model | `Qwen3-4B-Q4_K_M.gguf` from [Qwen/Qwen3-4B-GGUF](https://huggingface.co/Qwen/Qwen3-4B-GGUF), Apache 2.0 |
| Server | llama.cpp build b13731, Windows Vulkan build, on 127.0.0.1 |
| Hardware | Laptop with an NVIDIA RTX 3050 6 GB, Intel i5-13500H, 32 GB RAM, Windows 11, Python 3.12 |
| Settings | temperature 0, thinking off with `LLM_EXTRA_BODY='{"chat_template_kwargs": {"enable_thinking": false}}'`, `LLM_TIMEOUT=600` |

```bash
llama-server -m Qwen3-4B-Q4_K_M.gguf --host 127.0.0.1 --port 18473 --device Vulkan0 -ngl 99 -c 8192 -np 1 --alias qwen3-4b
python -m ledger_assist eval data/test.jsonl
python -m ledger_assist eval data/test.jsonl --examples 5
```

- The five examples were the gold entries of the first five training invoices, approved in a scratch queue. They come from the same generator as the test file, so expect less help on real invoices.
- Most errors were a wrong cost account. The validator cannot see those: with examples, 8 of 20 entries were wrong and unflagged, all for that reason.
- Without examples, the header errors were all in the supplier name: the model dropped the suffix "(synthetic)". Two of the 12 `wrong_but_unflagged` had only that error.
- The unparseable reply was `test-010`, a 0% VAT invoice. In a repeat without examples, the model left out the 2200 line, and the schema needs two lines.
- `triage` ran once on the six synthetic messages. Category and due date matched the gold answer in all six, and no check raised a flag. The drafts were not scored, and some asked for things nobody needs, such as the dates of an office closure.

Twenty easy synthetic invoices and one run prove little. An earlier try on a busy server without a GPU took 428 seconds for one invoice with a 1.7B model, so raise `LLM_TIMEOUT` on slow hardware.

## Fine-tuning

```bash
python -m ledger_assist export out/train.jsonl --gold data/train.jsonl   # synthetic start
pip install -r finetune/requirements.txt                                # separate Python 3.11+ environment
BASE_MODEL=<hugging-face-id> python finetune/train_lora.py out/train.jsonl
```

The training script has **not been run on a GPU**. There is also a limit on the model choice. As of 2026-12-27, `deepseek-ai/DeepSeek-V4.1-Flash` is on Hugging Face, but Transformers 5.27.1 has no `deepseek_v41` model class, so this script cannot load it. Use it with a model that `AutoModelForCausalLM` supports, or use a training stack that supports V4.1.

### Hosted: Fireworks

```bash
# separate Python 3.11+ environment, FIREWORKS_API_KEY set
git clone https://github.com/fw-ai-external/cookbook
git -C cookbook checkout 31ac78c
pip install -e ./cookbook/training
python finetune/fireworks_sft.py out/train.jsonl --i-may-upload-this-data

firectl model load-lora ledger-lora --serverless --wait
```

**We have not run this job.** The arguments come from the cookbook source at that commit. The script stops unless you confirm with the flag that you may upload the data. It costs money.

Then set `LLM_BASE_URL=https://api.fireworks.ai/inference/v1` and `LLM_MODEL=accounts/<ACCOUNT_ID>/models/ledger-lora`.

**Keep thinking mode on for this adapter.** The cookbook's `deepseek_v41` renderer trains each row in thinking mode with an empty thought:

| | Start of the prompt | End of the prompt | Trained answer |
|---|---|---|---|
| Training | `Reasoning Effort: 75 ...` | `<think>` | `</think>{"supplier": ...}` |
| Served with thinking on, default effort | `Reasoning Effort: 75 ...` | `<think>` | same as training |
| Served with thinking off | no such line | `</think>` | a prompt the adapter never saw |

So leave `LLM_EXTRA_BODY` empty for the adapter; the DeepSeek value in `.env.example` turns thinking off. The serving rows follow the chat template in the model's Hugging Face repository. We rendered one row locally with both: with thinking on, the prompt tokens are identical to training. We have not checked which defaults Fireworks applies. Read `out/fireworks/samples.jsonl` after the run starts, and compare it with what your host sends.

### Compare before and after

Run `eval` on the base model first, then on the tuned model with the same file. Without the first number you cannot tell whether training helped.

## Limits

- Redaction uses patterns. It does not remove names of people, street addresses or unlabelled national ids. Company names stay, because the entry needs the supplier.
- Redaction also misses a phone number with no label and no `+` (`Call me on 01 555 0142`), a non-European IBAN with no `IBAN` label, and an IBAN split by dots, even with a label.
- One cost line and one VAT rate per invoice in the synthetic data. No credit notes, reverse charge, partial VAT deduction, prepayments or foreign currency.
- Input is plain text. There is no PDF reading or OCR.
- The validator checks arithmetic and structure. It cannot tell whether a cost belongs in 4010 or 4070.
- Invoices that mention reverse charge, a credit note, USD, GBP or CHF are flagged for manual booking. Other unsupported cases may pass.
- The text of an invoice or message can still try to steer the model (prompt injection). A false date or amount that is written in a message passes the triage checks. The checks and the reviewer are the defence, so do not post entries or send drafts automatically.
- The triage checks compare the number of an amount, not its currency: a draft that says 500.00 USD passes when the message says 500.00 EUR.
- The triage checks do not read dates with a two-digit year. An invented `15/05/26` in a draft passes, and a correct due date is flagged when the message writes it that way.
- An amount without two decimals on the invoice is flagged even when it is right.
- The review database is a local file without user accounts or an audit log.
- Before you send client documents to any API, check your confidentiality and data protection duties. Redaction does not settle that question.

## License

MIT, see [LICENSE](LICENSE).
