# HR Policy Assistant

Answers HR policy questions from the policy PDFs. See [SPEC.md](SPEC.md).

**Status:** Milestone M1 (ingestion and search). No LLM or Groq key is used yet.

## Setup

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

```powershell
python -m app.ingest                                      # first run downloads the model
python -m app.search --domain leave "parental leave"
python -m app.search --domain travel "expense deadline" --top-k 2
```

Domains: `governance`, `conduct`, `eeo`, `leave`, `travel`, `compensation`.

## Test

```powershell
pytest -m "not live"   # fake embedder, no network
pytest -m live         # real model and PDFs
```

## Settings (environment variables)

`POLICY_DIR`, `DATA_DIR`, `LOG_DIR`, `EMBED_MODEL`, `CHUNK_DELIMITER`,
`CHUNK_SIZE` (400), `CHUNK_OVERLAP` (one-fifth of the size).
Run ingestion again after changing a chunking or model setting.
