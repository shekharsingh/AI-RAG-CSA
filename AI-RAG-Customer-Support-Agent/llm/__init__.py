"""
LLM Module

This module handles:
- LLM API interactions (OpenAI, Gemini, Claude)
- Prompt template management
- Response generation

Key Components:
- llm_client.py: Unified LLM client interface
- prompt_templates.py: Prompt template definitions
- response_generator.py: Response generation with context
"""

from .llm_client import LLMClient, LLMConfig, OpenAIClient, Message, LLMResponse
from .prompt_templates import PromptTemplates, get_rag_prompt, get_fallback_prompt, get_error_code_prompt, get_racadm_prompt
from .response_generator import ResponseGenerator

__all__ = [
    'LLMClient',
    'LLMConfig',
    'OpenAIClient',
    'Message',
    'LLMResponse',
    'PromptTemplates',
    'ResponseGenerator',
    'get_rag_prompt',
    'get_fallback_prompt',
    'get_error_code_prompt',
    'get_racadm_prompt',
]
