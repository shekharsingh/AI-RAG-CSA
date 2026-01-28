"""
================================================================================
CONTEXT BUILDER MODULE
================================================================================
PURPOSE:
    This module is responsible for building the context string from retrieved
    document chunks. It handles formatting, truncation, deduplication, and
    preparing context for the LLM prompt.

RESPONSIBILITIES:
    - Format retrieved chunks for LLM consumption
    - Handle token limits and truncation
    - Deduplicate overlapping content
    - Add source attribution to chunks
    - Reorder chunks for optimal context

================================================================================
ALGORITHM OVERVIEW:
================================================================================
1. Receive list of retrieved chunks with scores
2. Deduplicate overlapping content
3. Sort by relevance score (highest first)
4. Format each chunk with source info
5. Concatenate while respecting token limit
6. Return formatted context string

"""

# IMPLEMENTATION

from typing import List, Dict, Optional
import logging
import re

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ContextBuilder:
    
    def __init__(self, config: Optional[Dict] = None):
        config = config or {}
        self.max_tokens = config.get('max_tokens', 2000)
        self.chunk_separator = config.get('chunk_separator', "\n\n---\n\n")
        self.include_source = config.get('include_source', True)
        self.dedup_threshold = config.get('dedup_threshold', 0.9)
        self.logger = logging.getLogger(__name__)

    def _calculate_jaccard_similarity(self, text1: str, text2: str) -> float:
        # Tokenize texts into word sets
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())

        if not words1 or not words2:
            return 0.0

        # Calculate Jaccard similarity
        intersection = words1.intersection(words2)
        union = words1.union(words2)

        return len(intersection) / len(union) if union else 0.0

    def _deduplicate_chunks(self, chunks: List[Dict]) -> List[Dict]:
        if not chunks:
            return []

        unique_chunks = []

        for chunk in chunks:
            # Get chunk text (handle different formats)
            chunk_text = chunk.get('content') or chunk.get('text', '')
            if not chunk_text:
                continue

            # Check against already selected chunks
            is_duplicate = False
            for unique_chunk in unique_chunks:
                unique_text = unique_chunk.get('content') or unique_chunk.get('text', '')
                similarity = self._calculate_jaccard_similarity(chunk_text, unique_text)

                if similarity >= self.dedup_threshold:
                    is_duplicate = True
                    self.logger.debug(f"Skipping duplicate chunk (similarity: {similarity:.2f})")
                    break

            if not is_duplicate:
                unique_chunks.append(chunk)

        self.logger.info(f"Deduplicated {len(chunks)} chunks to {len(unique_chunks)} unique chunks")
        return unique_chunks

    def _sort_by_relevance(self, chunks: List[Dict]) -> List[Dict]:
        # Sort by score (higher is better) or by distance (lower is better)
        if chunks and 'score' in chunks[0]:
            return sorted(chunks, key=lambda x: x.get('score', 0), reverse=True)
        elif chunks and 'distance' in chunks[0]:
            return sorted(chunks, key=lambda x: x.get('distance', float('inf')))
        else:
            return chunks

    def _format_chunk(self, chunk: Dict, index: int) -> str:
        # Extract content
        content = chunk.get('content') or chunk.get('text', '')

        if not self.include_source:
            return content

        # Extract metadata
        metadata = chunk.get('metadata', {})
        source = metadata.get('source', 'Unknown')
        page = metadata.get('page', '')
        section = metadata.get('section', '')

        # Build source attribution
        source_parts = [f"[{index + 1}] Source: {source}"]
        if page:
            source_parts.append(f"Page {page}")
        if section:
            source_parts.append(f"Section: {section}")

        source_line = " | ".join(source_parts)

        return f"{source_line}\n{content}"

    def _count_tokens(self, text: str) -> int:
        # Simple approximation: ~1.3 tokens per word
        return int(len(text.split()) * 1.3)

    def _truncate_to_limit(self, text: str, max_tokens: int) -> str:
        # Count current tokens
        current_tokens = self._count_tokens(text)

        if current_tokens <= max_tokens:
            return text

        # Split into sentences
        sentences = re.split(r'[.!?]+\s+', text)

        # Add sentences until we hit the limit
        truncated_parts = []
        token_count = 0

        for sentence in sentences:
            sentence_tokens = self._count_tokens(sentence)
            if token_count + sentence_tokens > max_tokens:
                break
            truncated_parts.append(sentence)
            token_count += sentence_tokens

        truncated_text = '. '.join(truncated_parts)
        if truncated_text and not truncated_text.endswith('.'):
            truncated_text += '...'

        self.logger.warning(f"Truncated text from {current_tokens} to ~{token_count} tokens")
        return truncated_text

    def build(self, chunks: List[Dict]) -> str:
        if not chunks:
            self.logger.warning("No chunks provided to context builder")
            return ""

        # Deduplicate chunks
        unique_chunks = self._deduplicate_chunks(chunks)

        # Sort by relevance
        sorted_chunks = self._sort_by_relevance(unique_chunks)

        # Build context string
        context_parts = []
        total_tokens = 0

        for i, chunk in enumerate(sorted_chunks):
            # Format the chunk
            formatted_chunk = self._format_chunk(chunk, i)

            # Count tokens
            chunk_tokens = self._count_tokens(formatted_chunk)

            # Check if we exceed limit
            if total_tokens + chunk_tokens > self.max_tokens:
                # Try to truncate this chunk
                remaining_tokens = self.max_tokens - total_tokens
                if remaining_tokens > 50:  # Only add if we have meaningful space
                    truncated_chunk = self._truncate_to_limit(formatted_chunk, remaining_tokens)
                    context_parts.append(truncated_chunk)
                self.logger.info(f"Reached token limit. Using {i + 1} chunks out of {len(sorted_chunks)}")
                break

            # Add chunk to context
            context_parts.append(formatted_chunk)
            total_tokens += chunk_tokens

        # Join with separator
        context = self.chunk_separator.join(context_parts)

        self.logger.info(f"Built context with {len(context_parts)} chunks (~{total_tokens} tokens)")
        return context

    def get_sources(self, chunks: List[Dict]) -> List[Dict]:
        sources = []
        seen = set()

        for chunk in chunks:
            metadata = chunk.get('metadata', {})
            source = metadata.get('source', 'Unknown')

            if source not in seen:
                seen.add(source)
                source_info = {'source': source}

                if 'page' in metadata:
                    source_info['page'] = metadata['page']
                if 'section' in metadata:
                    source_info['section'] = metadata['section']

                sources.append(source_info)

        return sources
