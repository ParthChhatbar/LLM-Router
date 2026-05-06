"""Model adapters used by the router."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv

from classifier import estimate_tokens


load_dotenv(override=True)

SIMPLE_MODEL_ID = os.getenv("SIMPLE_MODEL_ID", "Qwen/Qwen2.5-7B-Instruct")
COMPLEX_MODEL_ID = os.getenv("COMPLEX_MODEL_ID", "models/gemini-flash-lite-latest")

SIMPLE_INPUT_COST_PER_1M = float(os.getenv("SIMPLE_INPUT_COST_PER_1M", "0"))
SIMPLE_OUTPUT_COST_PER_1M = float(os.getenv("SIMPLE_OUTPUT_COST_PER_1M", "0"))
COMPLEX_INPUT_COST_PER_1M = float(os.getenv("COMPLEX_INPUT_COST_PER_1M", "1.25"))
COMPLEX_OUTPUT_COST_PER_1M = float(os.getenv("COMPLEX_OUTPUT_COST_PER_1M", "10.00"))


def _configure_huggingface_token() -> None:
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
    if token:
        os.environ.setdefault("HF_TOKEN", token)
        os.environ.setdefault("HUGGINGFACEHUB_API_TOKEN", token)


@dataclass(frozen=True)
class ModelResponse:
    text: str
    model_name: str
    response_time_seconds: float
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float


def _estimate_cost(
    input_tokens: int,
    output_tokens: int,
    input_cost_per_1m: float,
    output_cost_per_1m: float,
) -> float:
    return (input_tokens / 1_000_000 * input_cost_per_1m) + (
        output_tokens / 1_000_000 * output_cost_per_1m
    )


def _message_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                chunks.append(str(item["text"]))
            else:
                chunks.append(str(item))
        return "\n".join(chunks)
    return str(content)


def call_simple_model(prompt: str) -> ModelResponse:
    """Run a cheap Hugging Face hosted text-generation model."""
    start = time.perf_counter()
    print(f"Using simple model via Hugging Face Inference API: {SIMPLE_MODEL_ID}")
    _configure_huggingface_token()

    hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
    if not hf_token:
        raise RuntimeError(
            "HF_TOKEN or HUGGINGFACEHUB_API_TOKEN is required for simple routing. "
            "Add it to your environment or a local .env file."
        )

    try:
        from huggingface_hub import InferenceClient
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency. Install project requirements with "
            "`pip install -r requirements.txt`."
        ) from exc

    client = InferenceClient(
        model=SIMPLE_MODEL_ID,
        provider=os.getenv("HF_PROVIDER", "auto"),
        token=hf_token,
        timeout=float(os.getenv("HF_TIMEOUT_SECONDS", "60")),
    )
    generation_prompt = (
        "You are a concise assistant for simple questions. "
        "Answer briefly and directly.\n\n"
        f"User: {prompt}\nAssistant:"
    )
    max_new_tokens = int(os.getenv("SIMPLE_MAX_NEW_TOKENS", "128"))
    temperature = float(os.getenv("SIMPLE_TEMPERATURE", "0.2"))

    try:
        text = client.text_generation(
            generation_prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True,
            return_full_text=False,
        )
    except Exception as text_generation_error:
        print(
            "Hugging Face text_generation call failed; "
            f"falling back to hosted chat completion: {text_generation_error}"
        )
        chat_response = client.chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": "You are a concise assistant for simple questions.",
                },
                {"role": "user", "content": prompt},
            ],
            max_tokens=max_new_tokens,
            temperature=temperature,
        )
        text = chat_response.choices[0].message.content

    text = str(text).strip()
    if not text:
        raise RuntimeError(
            "Hugging Face Inference API returned an empty response. Try another "
            "SIMPLE_MODEL_ID that supports the text-generation task."
        )
    elapsed = time.perf_counter() - start

    input_tokens = estimate_tokens(prompt)
    output_tokens = estimate_tokens(text)
    cost = _estimate_cost(
        input_tokens,
        output_tokens,
        SIMPLE_INPUT_COST_PER_1M,
        SIMPLE_OUTPUT_COST_PER_1M,
    )

    return ModelResponse(
        text=text,
        model_name=SIMPLE_MODEL_ID,
        response_time_seconds=elapsed,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        estimated_cost_usd=cost,
    )


def call_complex_model(prompt: str) -> ModelResponse:
    """Run a reasoning-capable Gemini model through LangChain."""
    start = time.perf_counter()
    print(f"Using complex model: {COMPLEX_MODEL_ID}")

    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError(
            "GOOGLE_API_KEY is required for complex routing. Add it to your "
            "environment or a local .env file."
        )

    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency. Install project requirements with "
            "`pip install -r requirements.txt`."
        ) from exc

    llm = ChatGoogleGenerativeAI(
        model=COMPLEX_MODEL_ID,
        temperature=float(os.getenv("COMPLEX_TEMPERATURE", "0.4")),
        max_tokens=int(os.getenv("COMPLEX_MAX_TOKENS", "2048")),
        timeout=int(os.getenv("COMPLEX_TIMEOUT_SECONDS", "60")),
        max_retries=int(os.getenv("COMPLEX_MAX_RETRIES", "2")),
    )
    message = llm.invoke(prompt)
    text = _message_to_text(message.content).strip()
    elapsed = time.perf_counter() - start

    usage = getattr(message, "usage_metadata", None) or {}
    input_tokens = int(usage.get("input_tokens") or estimate_tokens(prompt))
    output_tokens = int(usage.get("output_tokens") or estimate_tokens(text))
    cost = _estimate_cost(
        input_tokens,
        output_tokens,
        COMPLEX_INPUT_COST_PER_1M,
        COMPLEX_OUTPUT_COST_PER_1M,
    )

    return ModelResponse(
        text=text,
        model_name=COMPLEX_MODEL_ID,
        response_time_seconds=elapsed,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        estimated_cost_usd=cost,
    )
