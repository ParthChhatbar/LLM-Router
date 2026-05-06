"""Streamlit app for the intelligent LLM router."""

from __future__ import annotations

import streamlit as st
from dotenv import load_dotenv

load_dotenv(override=True)

from classifier import classify_prompt, estimate_tokens
from router import route_prompt


st.set_page_config(page_title="Smart LLM Router", layout="centered")

st.title("Smart LLM Router")
st.caption("Routes simple prompts to Hugging Face and complex prompts to Gemini.")

prompt = st.text_area(
    "Prompt",
    placeholder="Ask a short factual question or paste a deeper analysis prompt...",
    height=180,
)

col_a, col_b = st.columns([1, 2])
with col_a:
    submitted = st.button("Submit", type="primary", use_container_width=True)
with col_b:
    st.metric("Estimated input tokens", estimate_tokens(prompt))

if submitted:
    if not prompt.strip():
        st.warning("Enter a prompt first.")
    else:
        detected_complexity = classify_prompt(prompt)
        with st.spinner(f"Routing as {detected_complexity}..."):
            try:
                result = route_prompt(prompt)
            except Exception as exc:  # Streamlit should surface setup issues clearly.
                message = str(exc).strip() or repr(exc)
                st.error(message)
            else:
                st.subheader("Routing Decision")
                metric_cols = st.columns(4)
                metric_cols[0].metric("Complexity", result.complexity)
                metric_cols[1].metric("Selected model", result.selected_model)
                metric_cols[2].metric(
                    "Response time", f"{result.response_time_seconds:.2f}s"
                )
                metric_cols[3].metric(
                    "Estimated cost", f"${result.estimated_cost_usd:.6f}"
                )

                st.subheader("Token Usage")
                token_cols = st.columns(2)
                token_cols[0].metric("Input tokens", result.input_tokens)
                token_cols[1].metric("Output tokens", result.output_tokens)

                st.subheader("Final Response")
                st.write(result.response)
