"""Routing layer that chooses the right model for a prompt."""

from __future__ import annotations

from dataclasses import dataclass

from classifier import classify_prompt
from models import ModelResponse, call_complex_model, call_simple_model


@dataclass(frozen=True)
class RouteResult:
    complexity: str
    selected_model: str
    response: str
    response_time_seconds: float
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float


def route_prompt(prompt: str) -> RouteResult:
    complexity = classify_prompt(prompt)
    if complexity == "simple":
        model_response: ModelResponse = call_simple_model(prompt)
    else:
        model_response = call_complex_model(prompt)

    print(
        "Route complete: "
        f"complexity={complexity}, "
        f"model={model_response.model_name}, "
        f"time={model_response.response_time_seconds:.2f}s"
    )

    return RouteResult(
        complexity=complexity,
        selected_model=model_response.model_name,
        response=model_response.text,
        response_time_seconds=model_response.response_time_seconds,
        input_tokens=model_response.input_tokens,
        output_tokens=model_response.output_tokens,
        estimated_cost_usd=model_response.estimated_cost_usd,
    )
