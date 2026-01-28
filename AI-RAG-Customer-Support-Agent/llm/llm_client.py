"""
================================================================================
LLM CLIENT MODULE
================================================================================
PURPOSE:
    This module provides a unified interface for interacting with various
    Large Language Model APIs (OpenAI, Google Gemini, Anthropic Claude). Only 
    OpenAI is implemented right now. It abstracts away API differences so the 
    rest of the system can work with any LLM provider.

RESPONSIBILITIES:
    - Initialize connection to LLM API
    - Handle authentication (API keys)
    - Send prompts and receive responses
    - Handle rate limiting and retries
    - Track token usage for cost monitoring
"""

import os
from typing import List, Dict, Any, Optional, Generator
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
from enum import Enum
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from ../config/secrets.env
env_path = Path(__file__).parent.parent / "config" / "secrets.env"
load_dotenv(dotenv_path=env_path)


@dataclass
class LLMConfig:
    """Configuration for LLM client."""
    model: str = "gpt-4o-mini"
    api_key: Optional[str] = None
    temperature: float = 0.7
    max_tokens: int = 1024
    top_p: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    timeout: int = 30
    retry_attempts: int = 3


@dataclass
class Message:
    """Represents a chat message."""
    role: str  # 'system', 'user', 'assistant'
    content: str


@dataclass
class LLMResponse:
    """Response from LLM."""
    content: str
    model: str
    usage: Dict[str, int] = field(default_factory=dict)
    finish_reason: Optional[str] = None
    raw_response: Optional[Any] = None


class BaseLLMClient(ABC):
    """Abstract base class for LLM clients."""

    def __init__(self, config: LLMConfig):
        self.config = config

    @abstractmethod
    def generate(
        self,
        messages: List[Message],
        **kwargs
    ) -> LLMResponse:
        """Generate a response from the LLM."""
        pass

    @abstractmethod
    def generate_stream(
        self,
        messages: List[Message],
        **kwargs
    ) -> Generator[str, None, None]:
        """Generate a streaming response from the LLM."""
        pass


class OpenAIClient(BaseLLMClient):
    """Client for OpenAI API."""

    def __init__(self, config: LLMConfig):
        super().__init__(config)
        try:
            import openai
            api_key = config.api_key or os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OpenAI API key not provided")
            self.client = openai.OpenAI(api_key=api_key)
        except ImportError:
            raise ImportError("openai package not installed. Install with: pip install openai")

    def generate(
        self,
        messages: List[Message],
        **kwargs
    ) -> LLMResponse:
        """Generate a response using OpenAI."""
        formatted_messages = [
            {"role": msg.role, "content": msg.content}
            for msg in messages
        ]

        response = self.client.chat.completions.create(
            model=kwargs.get("model", self.config.model),
            messages=formatted_messages,
            temperature=kwargs.get("temperature", self.config.temperature),
            max_tokens=kwargs.get("max_tokens", self.config.max_tokens),
            top_p=kwargs.get("top_p", self.config.top_p),
            frequency_penalty=kwargs.get("frequency_penalty", self.config.frequency_penalty),
            presence_penalty=kwargs.get("presence_penalty", self.config.presence_penalty),
        )

        return LLMResponse(
            content=response.choices[0].message.content,
            model=response.model,
            usage={
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens
            },
            finish_reason=response.choices[0].finish_reason,
            raw_response=response
        )

    def generate_stream(
        self,
        messages: List[Message],
        **kwargs
    ) -> Generator[str, None, None]:
        """Generate a streaming response using OpenAI."""
        formatted_messages = [
            {"role": msg.role, "content": msg.content}
            for msg in messages
        ]

        stream = self.client.chat.completions.create(
            model=kwargs.get("model", self.config.model),
            messages=formatted_messages,
            temperature=kwargs.get("temperature", self.config.temperature),
            max_tokens=kwargs.get("max_tokens", self.config.max_tokens),
            stream=True
        )

        for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content


class LLMClient:
    """Unified interface for multiple LLM providers."""

    def __init__(self, config: Optional[LLMConfig] = None):
        self.config = config or LLMConfig()
        self.client = OpenAIClient(self.config)

    def chat(
        self,
        user_message: str,
        system_prompt: Optional[str] = None,
        history: Optional[List[Message]] = None,
        **kwargs
    ) -> LLMResponse:

        messages = []

        if system_prompt:
            messages.append(Message(role="system", content=system_prompt))

        if history:
            messages.extend(history)

        messages.append(Message(role="user", content=user_message))

        return self.client.generate(messages, **kwargs)

    def chat_stream(
        self,
        user_message: str,
        system_prompt: Optional[str] = None,
        history: Optional[List[Message]] = None,
        **kwargs
    ) -> Generator[str, None, None]:
        """
        Send a chat message and get a streaming response.

        Args:
            user_message: User's message
            system_prompt: Optional system prompt
            history: Optional conversation history
            **kwargs: Additional parameters for the LLM

        Yields:
            Response text chunks
        """
        messages = []

        if system_prompt:
            messages.append(Message(role="system", content=system_prompt))

        if history:
            messages.extend(history)

        messages.append(Message(role="user", content=user_message))

        yield from self.client.generate_stream(messages, **kwargs)


### Test Code start here
def main():
    """Test LLM client."""
    # Test with OpenAI (requires API key)
    config = LLMConfig(
        model="gpt-4o-mini",
        temperature=0.7
    )
    try:
        client = LLMClient(config)
        response = client.chat(
            user_message="What is the capital of France?",
            system_prompt="You are a helpful assistant."
        )
        print(f"Response: {response.content}")
        print(f"Usage: {response.usage}")
    except Exception as e:
        print(f"Error (this is expected without API key): {e}")

    print("\nLLM Client module loaded successfully!")


if __name__ == "__main__":
    main()

### Test code end here
