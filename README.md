# Smart LLM Router

A Streamlit and LangChain prototype that routes prompts to a cheap Hugging Face
Inference API model for simple work and a Gemini reasoning model for complex work.

## Features

- Rule-based `classify_prompt(prompt: str) -> str`
- Token-threshold and keyword-based routing
- Hugging Face hosted Inference API simple model handler
- Gemini complex model handler
- Streamlit UI with detected complexity, selected model, response, timing, and cost estimate
- Modular files: `classifier.py`, `models.py`, `router.py`, `app.py`

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and set `GOOGLE_API_KEY` and `HF_TOKEN`.

## Run

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Notes

- The simple route uses Hugging Face hosted inference and does not download
  model weights locally. Some hosted providers expose text-generation models
  through chat completion, so the app falls back to that when needed.
- Cost tracking is an estimate. Update the `*_COST_PER_1M` values in `.env`
  to match your current provider pricing.
- The default simple model is `Qwen/Qwen2.5-7B-Instruct`; set
  `SIMPLE_MODEL_ID` to another hosted text-generation model if needed.
