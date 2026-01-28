"""
RAG Pipeline Module

This module orchestrates the complete RAG flow:
1. Query intake and validation
2. Document retrieval from vector DB
3. Context building from retrieved chunks
4. Response generation with LLM
5. Fallback handling when needed

Key Components:
- rag_chain.py: Main orchestrator
- context_builder.py: Context preparation
- fallback_handler.py: Fallback scenarios
"""

from .rag_chain import RAGChain, create_rag_chain
from .context_builder import ContextBuilder
from .fallback_handler import FallbackHandler, FallbackReason

__all__ = [
    'RAGChain',
    'create_rag_chain',
    'ContextBuilder',
    'FallbackHandler',
    'FallbackReason',
]
