"""QA generation module using OllamaService.complete_native and top-k retrieved memories."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from llm.generation.ollama import OllamaService
    from storage.models import MemoryFact

DEFAULT_MODEL = "qwen3.5:4b"

QA_SYSTEM_PROMPT = (
    "You are a factual AI assistant. Answer the user's question using ONLY the provided conversation memories.\n"
    "Guidelines:\n"
    "1. Rely strictly on clear facts directly mentioned in the context.\n"
    "2. Be direct and concise.\n"
    "3. Do not assume or extrapolate beyond the provided text.\n"
    "4. If the answer cannot be determined from the provided memories, state that the answer cannot be determined from the memories."
)


def format_qa_context(memories: list[MemoryFact]) -> str:
    """Format final retrieved memories into context string for QA prompt.

    Args:
        memories: List of MemoryFact objects (final retrieved memories only).

    Returns:
        Formatted context string with provenance metadata (speaker, date/time) and content.
    """
    if not memories:
        return "No memories retrieved."

    formatted_items: list[str] = []
    for idx, mem in enumerate(memories, start=1):
        metadata = mem.metadata if isinstance(mem.metadata, dict) else {}
        speaker = metadata.get("speaker") or metadata.get("turn_speaker")
        date_str = (
            metadata.get("session_datetime")
            or metadata.get("timestamp")
            or metadata.get("source_timestamp")
            or metadata.get("date")
        )

        header_parts: list[str] = []
        if speaker:
            header_parts.append(f"Speaker: {speaker}")
        if date_str:
            header_parts.append(f"Date/Time: {date_str}")

        header = f" [{', '.join(header_parts)}]" if header_parts else ""
        formatted_items.append(f"Memory {idx}{header}:\n{mem.content}")

    return "\n\n".join(formatted_items)


async def generate_qa_answer(
    question: str,
    memories: list[MemoryFact],
    ollama_service: OllamaService,
    max_tokens: int = 128,
    temperature: float = 0.0,
) -> tuple[str, float]:
    """Generate answer for a QA prompt given question and final retrieved memories.

    Args:
        question: Question text.
        memories: List of top-K final retrieved MemoryFact objects.
        ollama_service: Initialized OllamaService instance.
        max_tokens: Maximum tokens for generation.
        temperature: Generation temperature.

    Returns:
        Tuple of (generated_answer_text, latency_ms).
    """
    context_str = format_qa_context(memories)
    user_prompt = f"Retrieved Memories:\n{context_str}\n\nQuestion: {question}\n\nAnswer:"
    messages = [{"role": "user", "content": user_prompt}]

    start_t = time.perf_counter()
    generated_text = await ollama_service.complete_native(
        messages=messages,
        system=QA_SYSTEM_PROMPT,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    elapsed_ms = (time.perf_counter() - start_t) * 1000.0

    return generated_text.strip(), elapsed_ms
