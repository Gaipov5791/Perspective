"""
llm_processing.py
-----------------
Handles Large Language Model (LLM) interactions for context-based question answering.

This module:
    - Connects to the Groq API using credentials from environment variables.
    - Builds a context string from retrieved documents.
    - Sends user questions along with context to the LLM.
    - Returns generated answers.

Functions:
    build_context(docs: list[dict]) -> str:
        Extracts relevant fields (explanation or reasoning) from document
        metadata and combines them into a single context string.

    ask_llm(question: str, docs: list[dict]) -> str:
        Builds context from the provided documents, sends it along with the
        question to the LLM, and returns the model's answer.

Environment Variables:
    GROQ_API_KEY (str): API key for authenticating with Groq.
"""


import os
from groq import Groq
from dotenv import load_dotenv
from app.logging.logging_config import setup_logger
from app.config import CHAT_MODEL

logger = setup_logger(__name__)

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def _format_doc(doc):
    meta = doc.get("metadata") or {}
    doc_type = meta.get("type")
    parts = []

    if doc_type == "counter-perspective":
        if meta.get("text"):
            parts.append(f"Counter-perspective: {meta['text']}")
        if meta.get("reasoning"):
            parts.append(f"Reasoning: {meta['reasoning']}")
    elif doc_type == "fact" or any(
        meta.get(k) for k in ("verdict", "explanation", "source_link")
    ):
        if meta.get("text"):
            parts.append(f"Claim: {meta['text']}")
        if meta.get("verdict"):
            parts.append(f"Verdict: {meta['verdict']}")
        if meta.get("explanation"):
            parts.append(f"Explanation: {meta['explanation']}")
        if meta.get("source_link"):
            parts.append(f"Source: {meta['source_link']}")
    else:
        fallback = (
            meta.get("text")
            or meta.get("explanation")
            or meta.get("reasoning")
            or ""
        )
        if fallback:
            parts.append(str(fallback))

    return " | ".join(parts)


def build_context(docs):
    return "\n".join(_format_doc(m) for m in docs)

def ask_llm(question, docs):
    context = build_context(docs)
    logger.debug(f"Generated context for LLM:\n{context}")
    prompt = f"""You are an assistant that answers based on context.

Context:
{context}

Question:
{question}
"""

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": "Use only the context to answer."},
            {"role": "user", "content": prompt},
        ],
    )
    logger.info("LLM response retrieved successfully.")
    return response.choices[0].message.content
