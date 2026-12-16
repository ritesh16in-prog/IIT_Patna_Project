# AI-Powered Complaint Document Processing

A batch workflow that extracts structured customer-case data, drafts a customer
email, and creates an internal case summary for each supported document in
`data/`. It loads the Qwen2.5-1.5B-Instruct model from the local
`models/Qwen2.5-1.5B-Instruct` folder and runs inference on the CPU using the
Python `transformers` library. It does not call a hosted Hugging Face inference
service, use Ollama, or use the OpenAI API.

## Requirements

- Python 3.10 or newer
- A CPU-compatible PyTorch installation
- The model files in `models/Qwen2.5-1.5B-Instruct` (or another local model
  folder configured with `HF_MODEL`); see "Download the model" below
- Python packages from `requirements.txt` (pydantic, python-dotenv, pypdf,
  python-docx, torch, transformers, huggingface_hub)
- Enough memory for the selected model (the default 1.5B model needs several GB)

## Setup and run

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install torch --index-url https://download.pytorch.org/whl/cpu
py -m pip install -r requirements.txt
py main.py
```

### Download the model

The `models/` folder is not stored in git (the weights are about 3 GB). Download
it once before running:

```powershell
py -m pip install -r requirements.txt
huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct --local-dir models/Qwen2.5-1.5B-Instruct
```

Alternatively, use Python:

```python
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen2.5-1.5B-Instruct", local_dir="models/Qwen2.5-1.5B-Instruct")
```

Ensure the model files are already available locally before running the
application. The model loader is configured for offline use below; it will not
download missing model files.

Put `.txt`, `.pdf`, and/or `.docx` files in `data/`. The folder already contains
sample complaints (`complaint_001.txt` through `complaint_014`).

## Configuration (`.env`)

Settings are loaded automatically from a `.env` file in the project root
(`python-dotenv`). Create it with this content; real environment variables take
precedence over it. Keep `.env` out of version control (already in `.gitignore`).

```ini
DATA_DIR=data
OUTPUT_DIR=output
HF_MODEL=models/Qwen2.5-1.5B-Instruct
HF_MAX_NEW_TOKENS=512
MAX_WORKERS=3
BATCH_SIZE=3
HF_HUB_OFFLINE=1
```

- `HF_MODEL` is the local model folder path. Despite the variable name, the
  application uses this path to load local model files and does not send
  inference requests to a hosted Hugging Face service.
- `HF_HUB_OFFLINE=1` prevents attempts to fetch missing model files. The model
  folder must therefore be present before running.
- Use an instruction-tuned model; base models may not follow prompts reliably.
- `MAX_WORKERS` is the number of documents processed in parallel (default 3,
  capped at `BATCH_SIZE`). On CPU the workers share the same cores, so more
  workers do not always mean faster runs.
- `BATCH_SIZE` is the number of documents per batch (default 3); the report is
  saved after each batch.

## Project structure

```text
IIT_Patna_Project/
├── main.py                        # Entry point: batching, parallelism, resume, report
├── requirements.txt               # Python dependencies
├── README.md                      # Project documentation
├── .env                           # Local settings (optional, not for sharing)
├── .gitignore
│
├── complaint_processor/           # Application package
│   ├── __init__.py
│   ├── document_loader.py         # Finds files, extracts text (.txt / .pdf / .docx)
│   ├── transformers_client.py     # Loads local Qwen model, generates text/JSON on CPU
│   ├── workflow.py                # Prompts + validation: case, email, summary
│   ├── models.py                  # Pydantic schemas and email/summary renderers
│   └── outputs.py                 # Writes JSON/TXT/CSV outputs; resume logic
│
├── data/                          # INPUT: complaint documents
│   ├── complaint_001.txt
│   ├── complaint_002.pdf
│   ├── complaint_003.docx
│   └── ...                        # complaint_004 ... complaint_014
│
├── models/                        # LOCAL MODEL (not in git; download separately)
│   └── Qwen2.5-1.5B-Instruct/
│       ├── config.json
│       ├── generation_config.json
│       ├── model.safetensors      # ~3 GB weights
│       ├── tokenizer.json / tokenizer_config.json
│       └── vocab.json / merges.txt
│
├── output/                        # OUTPUT: generated results (not in git)
│   ├── structured_data/           # <name>_<ext>.json  - case + email + summary
│   ├── customer_emails/           # <name>_<ext>.txt   - rendered customer email
│   ├── case_summaries/            # <name>_<ext>.txt   - rendered internal summary
│   └── final_report.csv           # one row per document
│
└── tests/
    └── test_workflow.py           # Unit tests
```

| Folder / file | Role | In git? |
| --- | --- | --- |
| `main.py` | Orchestrates the whole run | Yes |
| `complaint_processor/` | All processing logic | Yes |
| `data/` | Input complaints to process | Yes |
| `models/` | Qwen model weights | No (download) |
| `output/` | Generated emails, summaries, JSON, CSV | No |
| `.venv/` | Python virtual environment | No |
| `tests/` | Automated tests | Yes |

## Workflow

```text
data/*.txt|pdf|docx
        |
        v
 1. Discover documents ----> unsupported/temp files are skipped with a warning
        |
        v
 2. Resume check ----------> documents with valid saved outputs are skipped
        |
        v
 3. Batches (BATCH_SIZE) processed by MAX_WORKERS parallel workers
        |   for each document:
        v
 4. Extract text (txt: utf-8/cp1252, pdf: pypdf, docx: python-docx)
        |
        v
 5. Extract case data  ---> ComplaintCase (validated)
        |
        +--------------------------+
        v                          v
 6a. Customer email          6b. Internal case summary     (run in parallel,
     CustomerEmail               CaseSummary                both validated)
        |                          |
        +------------+-------------+
                     v
 7. Render email/summary text from validated fields and save
        |
        v
 8. Update output/final_report.csv after every batch
```

1. **Discover** – `.txt`, `.pdf`, and `.docx` files in `DATA_DIR` are
   processed in name order. Other files are skipped with a warning.
2. **Resume** – if the JSON, email, and summary outputs for a document already
   exist and are consistent, the document is not reprocessed. Delete its files
   under `output/` to force a rerun.
3. **Batching** – pending documents are processed in batches of `BATCH_SIZE`
   using up to `MAX_WORKERS` threads; progress is logged per batch and overall.
   CPU threads for PyTorch are split across the workers.
4. **Text extraction** – the loader reads the file by format. PDFs use embedded
   text only (no OCR).
5. **Case extraction** – the model returns JSON that is validated as
   `ComplaintCase`: customer name, email, phone, complaint category, issue
   description, resolution provided, `complaint`, `escalation_required`,
   `supporting_document_available`, and overall case status.
6. **Email and summary** – using the document text and the extracted case, the
   model drafts a customer email (greeting, acknowledgment, resolution or
   review, sign-off) and an internal case summary (overview, key issue, action
   taken, current status, recommended next action). Both are validated.
   JSON generation is prompt-guided rather than grammar-constrained; output
   that cannot be parsed or validated marks the document as failed.
7. **Save** – the email and summary text are rendered from the validated
   fields, never from raw model output.
8. **Report** – `output/final_report.csv` is rewritten after each batch, so
   partial progress is kept if a run is interrupted.

## Model workflow (Qwen2.5-1.5B-Instruct via Transformers)

The model is handled by `TransformersClient`
([transformers_client.py](complaint_processor/transformers_client.py)):

```text
prompt (document text [+ extracted case])
   + JSON Schema generated from a Pydantic model
        |
        v
 apply the model's chat template  (user message + generation prompt)
        |
        v
 tokenize -> model.generate()  (CPU, greedy decoding, max HF_MAX_NEW_TOKENS)
        |
        v
 decode only the newly generated tokens
        |
        v
 keep text from the first "{" to the last "}"  -> json.loads()
        |
        v
 Pydantic validation  -> typed object, or the document is marked failed
```

- **Loading** – the tokenizer and `AutoModelForCausalLM` are loaded once, lazily,
  from the local `HF_MODEL` folder, moved to the CPU, and put in `eval()` mode.
  A lock makes sure parallel workers share one loaded model.
- **Deterministic output** – `do_sample=False` (greedy decoding), so the same
  document gives the same result on the same setup.
- **Threads** – PyTorch CPU threads are divided among the workers
  (`cpu_count // (workers * 2)`) to avoid oversubscribing the cores.
- **Three model calls per document**, each with its own prompt:
  1. *Case extraction* – the document only; returns `ComplaintCase`.
  2. *Customer email* – document + extracted case; returns `CustomerEmail`.
  3. *Case summary* – document + extracted case; returns `CaseSummary`.
  Calls 2 and 3 run in parallel after call 1 finishes.
- **Prompt rules** – the prompts tell the model to use only facts in the
  document, use `null`/`Unknown`/`None stated` for missing values, and not
  invent names, dates, actions, or policies.

## Pydantic usage

Pydantic (v2) defines and enforces the data contract between the model and the
rest of the application ([models.py](complaint_processor/models.py)).

| Model | Purpose |
| --- | --- |
| `ComplaintCase` | Extracted case fields: name, email, phone, category, issue, resolution, `complaint`, `escalation_required`, `supporting_document_available`, status |
| `CustomerEmail` | `greeting`, `acknowledgment`, `resolution_or_review`, `sign_off`; `render()` builds the email text |
| `CaseSummary` | `case_overview`, `key_issue`, `action_taken`, `current_status`, `recommended_next_action`; `render()` builds the summary text |
| `StructuredComplaintOutput` | Combines the three above; saved as the JSON file |
| `ProcessingResult` | Per-document result: `source_file`, `status`, the three objects, and `error` |

How Pydantic is used:

1. **Schema for the prompt** – `Model.model_json_schema()` produces the JSON
   Schema (including each field's description) that is appended to the prompt,
   so the model knows the exact fields and types to return.
2. **Validation of model output** – `Model.model_validate(data)` checks the
   parsed JSON for missing fields, wrong types, and empty required strings
   (`min_length=1`). Invalid output raises an error and the document is
   recorded as failed instead of saving bad data.
3. **Serialization** – `model_dump_json()` writes the structured JSON file and
   passes the extracted case into the email and summary prompts.
4. **Resume support** – `model_validate_json()` reloads saved JSON so finished
   documents can be skipped on the next run.

## Output files

For a document such as `complaint_001.txt`, the output stem is
`complaint_001_txt`:

| Path | Content |
| --- | --- |
| `output/structured_data/complaint_001_txt.json` | Case data, customer email, and case summary |
| `output/customer_emails/complaint_001_txt.txt` | Rendered customer email |
| `output/case_summaries/complaint_001_txt.txt` | Rendered internal case summary |
| `output/final_report.csv` | One row per document: status, case fields, email, summary, output paths, error |

## Running the tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover tests
```

Individual unreadable or unsupported documents are recorded as failed in the
CSV and do not stop the rest of the batch. The run exits with a non-zero status
if any eligible document fails. PDF processing extracts embedded text; it does
not perform OCR on scanned images.

## Privacy

Documents and inference stay on the local machine. The application does not
send document text to a hosted inference service. Model files must be made
available locally before running.
