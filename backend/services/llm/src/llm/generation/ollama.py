"""Ollama-backed LLM text generation service using OpenAI-compatible endpoint."""

import json
import os
from typing import Any

import httpx
from openai import AsyncOpenAI

from llm.generation.base import AbstractLLMService, LLMError


class OllamaService(AbstractLLMService):
    """LLM service backed by a local Ollama instance."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str = "qwen3.5:4b",
        api_key: str | None = None,
    ) -> None:
        """Initialize the Ollama service.

        Args:
            base_url: Ollama base URL. If None, reads OLLAMA_BASE_URL from env or defaults to http://localhost:11434.
            model: Ollama model name. Defaults to qwen3.5:4b.
            api_key: Optional API key. Defaults to "ollama" if None.
        """
        raw_url = base_url or os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
        clean_url = raw_url.rstrip("/")
        if not clean_url.endswith("/v1"):
            clean_url = f"{clean_url}/v1"

        resolved_model = model or os.environ.get("OLLAMA_MODEL", "qwen3.5:4b")
        resolved_key = api_key or os.environ.get("OLLAMA_API_KEY", "ollama")

        self.base_url = clean_url
        self._model = resolved_model
        self._client = AsyncOpenAI(
            base_url=self.base_url,
            api_key=resolved_key,
            timeout=120.0,
            max_retries=0,
        )

    @property
    def model(self) -> str:
        """Return the configured model name."""
        return self._model

    async def complete(
        self,
        messages: list[dict[str, str]],
        system: str = "",
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        """Generate a text completion from a list of messages.

        Args:
            messages: Conversation messages in {"role": ..., "content": ...} format.
            system: System prompt to guide the model.
            temperature: Sampling temperature.
            max_tokens: Optional maximum completion tokens.

        Returns:
            The model's text response.

        Raises:
            LLMError: If the request fails.
        """
        try:
            sdk_messages: list[dict[str, str]] = []
            if system:
                sdk_messages.append({"role": "system", "content": system})
            sdk_messages.extend(messages)

            create_kwargs: dict[str, Any] = {
                "model": self._model,
                "messages": sdk_messages,
                "temperature": temperature,
            }
            if max_tokens is not None:
                create_kwargs["max_tokens"] = max_tokens
            response = await self._client.chat.completions.create(**create_kwargs)
            content = response.choices[0].message.content
            if content is None:
                return ""
            return content
        except LLMError:
            raise
        except Exception as e:
            raise LLMError(f"Ollama completion failed: {e}") from e

    async def complete_with_tool(
        self,
        messages: list[dict[str, str]],
        tool: dict[str, Any],
        system: str = "",
    ) -> dict[str, Any]:
        """Generate a completion that invokes a specified tool.

        Args:
            messages: Conversation messages in {"role": ..., "content": ...} format.
            tool: Tool definition dict with name, description, and input_schema.
            system: System prompt to guide the model.

        Returns:
            The tool input dict extracted from the model's tool_call.

        Raises:
            LLMError: If the request fails.
        """
        try:
            sdk_messages: list[dict[str, str]] = []
            if system:
                sdk_messages.append({"role": "system", "content": system})
            sdk_messages.extend(messages)

            openai_tool = {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": tool["input_schema"],
                },
            }

            response = await self._client.chat.completions.create(
                model=self._model,
                messages=sdk_messages,
                tools=[openai_tool],
                tool_choice={"type": "function", "function": {"name": tool["name"]}},
                temperature=0,
            )

            tool_calls = response.choices[0].message.tool_calls
            if not tool_calls:
                raise LLMError("No tool_call found in response")

            args = tool_calls[0].function.arguments
            if isinstance(args, dict):
                return args
            try:
                return json.loads(args)
            except (json.JSONDecodeError, TypeError) as e:
                raise LLMError("Failed to parse tool arguments") from e
        except LLMError:
            raise
        except Exception as e:
            raise LLMError(f"Ollama tool completion failed: {e}") from e

    async def complete_native(
        self,
        messages: list[dict[str, str]],
        system: str = "",
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        """Generate a text completion using Ollama's native /api/chat endpoint with thinking disabled.

        This uses Ollama's native API specifically to disable Qwen reasoning (`"think": false`)
        so response content is returned directly in message.content.

        Args:
            messages: Conversation messages in {"role": ..., "content": ...} format.
            system: System prompt to guide the model.
            temperature: Sampling temperature.
            max_tokens: Optional maximum completion tokens.

        Returns:
            The model's text response.

        Raises:
            LLMError: If the request fails.
        """
        try:
            base_native_url = self.base_url.removesuffix("/v1").rstrip("/")
            url = f"{base_native_url}/api/chat"

            formatted_messages: list[dict[str, str]] = []
            if system:
                formatted_messages.append({"role": "system", "content": system})
            formatted_messages.extend(messages)

            options: dict[str, Any] = {"temperature": temperature}
            if max_tokens is not None:
                options["num_predict"] = max_tokens

            payload: dict[str, Any] = {
                "model": self._model,
                "messages": formatted_messages,
                "stream": False,
                "think": False,
                "keep_alive": "30m",
                "options": options,
            }

            async with httpx.AsyncClient(timeout=120.0) as client:
                response = await client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()

            message = data.get("message")
            if not isinstance(message, dict):
                return ""
            content = message.get("content")
            if content is None:
                return ""
            return str(content)
        except LLMError:
            raise
        except Exception as e:
            raise LLMError(f"Ollama native completion failed: {e}") from e
