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

Put `.txt`, `.pdf`, and/or `.docx` files in `data/`. The included
`data/sample_complaint.txt` is a small example.

## Configuration (`.env`)

Settings are loaded automatically from a `.env` file in the project root
(`python-dotenv`). Create it with this content; real environment variables take
precedence over it. Keep `.env` out of version control (already in `.gitignore`).

```ini
DATA_DIR=data
OUTPUT_DIR=output
HF_MODEL=models/Qwen2.5-1.5B-Instruct
HF_MAX_NEW_TOKENS=512
MAX_WORKERS=4
HF_HUB_OFFLINE=1
```

- `HF_MODEL` is the local model folder path. Despite the variable name, the
  application uses this path to load local model files and does not send
  inference requests to a hosted Hugging Face service.
- `HF_HUB_OFFLINE=1` prevents attempts to fetch missing model files. The model
  folder must therefore be present before running.
- Use an instruction-tuned model; base models may not follow prompts reliably.
- `MAX_WORKERS` is the number of documents processed in parallel. On CPU the
  workers share the same cores, so more workers do not always mean faster runs.

## Workflow and outputs

For each document, the workflow:

1. Extracts text based on the file format.
2. Uses Transformers to generate structured case data, a customer email, and an
   internal summary. All three are validated against Pydantic schemas. JSON
   generation is prompt-guided rather than grammar-constrained; output that
   cannot be parsed or validated is recorded as a failure.
3. Renders the email and summary from their validated fields rather than saving
   unvalidated model responses.
4. Saves the combined structured result under `output/structured_data/` and
   rendered text files under `output/customer_emails/` and
   `output/case_summaries/`.
5. Writes a consolidated `output/final_report.csv`.

Individual unreadable or unsupported documents are recorded as failed in the
CSV and do not stop the rest of the batch. The run exits with a non-zero status
if any eligible document fails. PDF processing extracts embedded text; it does
not perform OCR on scanned images.

## Privacy

Documents and inference stay on the local machine. The application does not
send document text to a hosted inference service. Model files must be made
available locally before running.
