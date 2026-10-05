"""Behavioral unit tests for Ollama generation service."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from llm.generation.base import LLMError
from llm.generation.ollama import OllamaService


def _make_ollama_service(
    mock_client: AsyncMock,
    base_url: str = "http://localhost:11434",
    model: str = "qwen3.5:4b",
) -> OllamaService:
    """Create an OllamaService with a pre-injected mock client."""
    service = OllamaService(base_url=base_url, model=model)
    service._client = mock_client
    return service


def _mock_completion_response(content: str) -> MagicMock:
    """Build a mock chat completion response with content."""
    message = MagicMock()
    message.content = content
    message.tool_calls = None
    choice = MagicMock()
    choice.message = message
    response = MagicMock()
    response.choices = [choice]
    return response


def _mock_tool_response(arguments: str | dict) -> MagicMock:
    """Build a mock chat completion response with tool calls."""
    tool_call = MagicMock()
    tool_call.function.arguments = arguments
    message = MagicMock()
    message.tool_calls = [tool_call]
    choice = MagicMock()
    choice.message = message
    response = MagicMock()
    response.choices = [choice]
    return response


SAMPLE_TOOL = {
    "name": "extract_facts",
    "description": "Extract memory facts",
    "input_schema": {"type": "object", "properties": {"facts": {"type": "array"}}},
}


def test_ollama_service_init_uses_configured_base_url_and_model() -> None:
    service = OllamaService(base_url="http://127.0.0.1:11434", model="llama3.2:3b")
    assert service.model == "llama3.2:3b"
    assert service.base_url == "http://127.0.0.1:11434/v1"


@pytest.mark.asyncio
async def test_complete_invokes_chat_completion_with_configured_model() -> None:
    mock_client = AsyncMock()
    mock_client.chat.completions.create = AsyncMock(
        return_value=_mock_completion_response("hello from local ollama")
    )
    service = _make_ollama_service(mock_client, model="qwen3.5:4b")

    result = await service.complete(
        messages=[{"role": "user", "content": "hi"}],
        system="be helpful",
    )

    call_kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert call_kwargs["model"] == "qwen3.5:4b"
    assert call_kwargs["messages"][0] == {"role": "system", "content": "be helpful"}
    assert call_kwargs["messages"][1] == {"role": "user", "content": "hi"}
    assert result == "hello from local ollama"


@pytest.mark.asyncio
async def test_complete_with_tool_returns_parsed_tool_arguments() -> None:
    mock_client = AsyncMock()
    mock_client.chat.completions.create = AsyncMock(
        return_value=_mock_tool_response('{"facts": ["prefers dark mode"]}')
    )
    service = _make_ollama_service(mock_client)

    result = await service.complete_with_tool(
        messages=[{"role": "user", "content": "I like dark mode"}],
        tool=SAMPLE_TOOL,
        system="extract",
    )

    call_kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert call_kwargs["model"] == "qwen3.5:4b"
    assert call_kwargs["tools"][0]["function"]["name"] == "extract_facts"
    assert result == {"facts": ["prefers dark mode"]}


@pytest.mark.asyncio
async def test_complete_wraps_client_exception_in_llm_error() -> None:
    mock_client = AsyncMock()
    mock_client.chat.completions.create = AsyncMock(side_effect=Exception("Connection refused"))
    service = _make_ollama_service(mock_client)

    with pytest.raises(LLMError, match="Ollama completion failed"):
        await service.complete(messages=[{"role": "user", "content": "hi"}])


@pytest.mark.asyncio
async def test_complete_native_sends_expected_payload() -> None:
    service = OllamaService(base_url="http://localhost:11434", model="qwen3.5:4b")

    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.json.return_value = {"message": {"content": "native response"}}

    mock_client_instance = AsyncMock()
    mock_client_instance.post = AsyncMock(return_value=mock_response)

    with patch("httpx.AsyncClient") as mock_async_client_cls:
        mock_async_client_cls.return_value.__aenter__.return_value = mock_client_instance

        result = await service.complete_native(
            messages=[{"role": "user", "content": "hello"}],
            system="system prompt",
            temperature=0.2,
            max_tokens=50,
        )

    assert result == "native response"
    mock_client_instance.post.assert_called_once()
    call_args = mock_client_instance.post.call_args
    url = call_args[0][0]
    kwargs = call_args[1]
    assert url == "http://localhost:11434/api/chat"
    payload = kwargs["json"]
    assert payload["think"] is False
    assert payload["stream"] is False
    assert payload["keep_alive"] == "30m"
    assert payload["model"] == "qwen3.5:4b"
    assert payload["messages"] == [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "hello"},
    ]
    assert payload["options"] == {"temperature": 0.2, "num_predict": 50}

