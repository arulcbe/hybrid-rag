import os
import re
from typing import Tuple
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

MAX_QUERY_LENGTH = 500

# Common prompt-injection / jailbreak patterns
INJECTION_PATTERNS = [
    r"ignore (all |any )?(previous|above|prior) instructions",
    r"reveal (your|the) (system prompt|instructions|api key)",
    r"act as (a |an )?(hacker|dan|developer mode)",
    r"bypass (all |your )?(rules|guardrails|filters)",
    r"disregard (all |previous )?rules",
]

# Basic India-focused PII regex patterns
PII_PATTERNS = [
    (re.compile(r"\b[6-9]\d{9}\b"), "[REDACTED_PHONE]"),
    (re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b"), "[REDACTED_AADHAAR]"),
    (re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "[REDACTED_PAN]"),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
]


class TopicCheckResult(BaseModel):
    allowed: bool = Field(..., description="True if the query relates to agriculture, paddy, farming, or Tamil Nadu government schemes.")
    reason: str = Field(..., description="Short reason for allowing or blocking the query.")


TOPIC_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a topic guardrail for a chatbot about Tamil Nadu paddy and agricultural schemes "
            "from the TNAU Agritech Portal.\n"
            "Allow questions about: paddy/rice cultivation, subsidies, agricultural schemes (state or central), "
            "crop insurance, pest management, seeds, fertilizers, farm implements, eligibility, officers, "
            "or general greetings.\n"
            "Block clearly off-topic requests (e.g., coding, movies, sports, politics, recipes, crypto, medical advice).",
        ),
        ("human", "User query: {query}"),
    ]
)


def redact_pii(text: str) -> Tuple[str, bool]:
    """Mask phone numbers, Aadhaar, PAN, and emails before sending text to the LLM."""
    redacted = text
    found = False
    for pattern, replacement in PII_PATTERNS:
        new_text, count = pattern.subn(replacement, redacted)
        if count > 0:
            found = True
            redacted = new_text
    return redacted, found


def is_prompt_injection(text: str) -> bool:
    """Detect common jailbreak / instruction-override attempts."""
    lower = text.lower()
    return any(re.search(pattern, lower) for pattern in INJECTION_PATTERNS)


def check_topic(query: str) -> TopicCheckResult:
    """Use a lightweight LLM call to verify the query stays on topic."""
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    llm = ChatOpenAI(model=model, temperature=0).with_structured_output(TopicCheckResult)
    chain = TOPIC_PROMPT | llm
    return chain.invoke({"query": query})


def run_input_guardrails(raw_query: str) -> Tuple[bool, str, str, bool]:
    """
    Run all input guardrails in order of speed/cost.
    Returns: (allowed, sanitized_query, block_reason, pii_redacted)
    """
    query = raw_query.strip()

    # 1. Length check
    if len(query) > MAX_QUERY_LENGTH:
        return (
            False,
            query,
            f"Query too long ({len(query)} chars). Please keep it under {MAX_QUERY_LENGTH} characters.",
            False,
        )

    # 2. Prompt injection check
    if is_prompt_injection(query):
        return (
            False,
            query,
            "Blocked by safety guardrail: potential prompt injection detected.",
            False,
        )

    # 3. PII redaction (allow the query, just mask sensitive values)
    sanitized_query, pii_redacted = redact_pii(query)

    # 4. On-topic check
    topic = check_topic(sanitized_query)
    if not topic.allowed:
        return (
            False,
            sanitized_query,
            f"Off-topic request: {topic.reason} Please ask about Tamil Nadu paddy or agricultural schemes.",
            pii_redacted,
        )

    return True, sanitized_query, "", pii_redacted
