"""
Embeddings Module

This module handles:
- Converting document chunks to vector embeddings
- Storing embeddings in vector database (ChromaDB)
- Managing the embedding model

Key Components:
- create_embeddings.py: Main script for embedding creation
- vector_store/: ChromaDB persistent storage
"""

from .create_embeddings import EmbeddingPipeline, EmbeddingConfig

__all__ = ['EmbeddingPipeline', 'EmbeddingConfig']
