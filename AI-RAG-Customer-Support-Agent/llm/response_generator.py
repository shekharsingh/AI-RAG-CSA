"""
================================================================================
RESPONSE GENERATOR MODULE
================================================================================
PURPOSE:
    This module is responsible for generating the final response to user queries.
    It combines retrieved context with the query, constructs the prompt, calls
    the LLM, and post-processes the response.

RESPONSIBILITIES:
    - Build the final prompt from context and query
    - Call the LLM client to generate response
    - Post-process the response (formatting, citations)
    - Handle edge cases (empty context, long context)

================================================================================
ALGORITHM OVERVIEW:
================================================================================
1. Receive query and retrieved context chunks
2. Validate and prepare context
3. Select appropriate prompt template
4. Format the complete prompt
5. Call LLM to generate response
6. Post-process the response
7. Add source citations if configured
8. Return final response

"""

# IMPLEMENTATION

from typing import List, Dict, Optional, Any
import logging
from datetime import datetime
import re

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ResponseGenerator:
    """
    Generates responses by combining context with LLM generation.
    """

    def __init__(
        self,
        llm_client,
        prompt_templates,
        config: Optional[Dict] = None
    ):
        """
        Initialize the response generator.

        Args:
            llm_client: Instance of LLM client
            prompt_templates: Instance of PromptTemplates
            config: Optional configuration dictionary
        """
        self.llm_client = llm_client
        self.prompt_templates = prompt_templates

        # Configuration
        config = config or {}
        self.max_context_tokens = config.get('max_context_tokens', 2000)
        self.add_citations = config.get('add_citations', True)
        self.max_chunks = config.get('max_chunks', 5)

        logger.info("ResponseGenerator initialized")

    def _count_tokens(self, text: str) -> int:
        """
        Count tokens in text (rough approximation).

        For more accurate counting with OpenAI models, consider using tiktoken.
        This is a simple word-based estimation.

        Args:
            text: Text to count tokens for

        Returns:
            Estimated token count
        """
        # Simple approximation: ~1.3 tokens per word on average
        return int(len(text.split()) * 1.3)

    def _prepare_context(self, context_chunks: List[Dict]) -> str:
        """
        Prepare context string from retrieved chunks.

        Args:
            context_chunks: List of dicts with 'content'/'text', 'metadata', 'score'

        Returns:
            Formatted context string with source attributions
        """
        if not context_chunks:
            return ""

        # Sort chunks by relevance score (highest first) if score exists
        sorted_chunks = sorted(
            context_chunks,
            key=lambda x: x.get('score', x.get('distance', 0)),
            reverse=True
        )

        context_parts = []
        total_tokens = 0

        for i, chunk in enumerate(sorted_chunks):
            if i >= self.max_chunks:
                break

            # Extract content (handle different formats)
            content = chunk.get('content') or chunk.get('text', '')
            if not content:
                continue

            # Check token limit
            chunk_tokens = self._count_tokens(content)
            if total_tokens + chunk_tokens > self.max_context_tokens:
                logger.warning(f"Context token limit reached. Using {i} chunks.")
                break

            # Extract metadata
            metadata = chunk.get('metadata', {})
            source = metadata.get('source', 'Unknown')
            page = metadata.get('page', '')
            section = metadata.get('section', '')

            # Format source attribution
            source_info = f"[Source: {source}"
            if page:
                source_info += f", Page {page}"
            if section:
                source_info += f", Section: {section}"
            source_info += "]"

            # Add to context
            context_parts.append(f"{source_info}\n{content}\n")
            total_tokens += chunk_tokens

        return "\n".join(context_parts)

    def _calculate_confidence(self, context_chunks: List[Dict]) -> float:
        """
        Calculate confidence score based on retrieval quality.

        Args:
            context_chunks: List of retrieved chunks with scores

        Returns:
            Confidence score between 0 and 1
        """
        if not context_chunks:
            return 0.0

        # Get scores (handle both 'score' and 'distance' formats)
        scores = []
        for chunk in context_chunks[:self.max_chunks]:
            if 'score' in chunk:
                scores.append(chunk['score'])
            elif 'distance' in chunk:
                # Convert distance to similarity (assuming smaller distance = better)
                # Normalize distance to 0-1 range (inverse)
                distance = chunk['distance']
                similarity = 1 / (1 + distance)  # Convert distance to similarity
                scores.append(similarity)

        if not scores:
            return 0.5  # Default middle confidence

        # Calculate average of top scores
        avg_score = sum(scores) / len(scores)
        return min(max(avg_score, 0.0), 1.0)  # Clamp to [0, 1]

    def _extract_sources(self, context_chunks: List[Dict]) -> List[Dict[str, Any]]:
        """
        Extract unique sources from context chunks.

        Args:
            context_chunks: List of retrieved chunks

        Returns:
            List of source information dictionaries
        """
        sources = []
        seen_sources = set()

        for chunk in context_chunks[:self.max_chunks]:
            metadata = chunk.get('metadata', {})
            source = metadata.get('source', 'Unknown')

            # Create unique identifier
            source_id = f"{source}_{metadata.get('page', '')}_{metadata.get('section', '')}"

            if source_id not in seen_sources:
                seen_sources.add(source_id)
                source_info = {
                    'source': source,
                    'relevance': chunk.get('score', chunk.get('distance', 0))
                }
                if 'page' in metadata:
                    source_info['page'] = metadata['page']
                if 'section' in metadata:
                    source_info['section'] = metadata['section']

                sources.append(source_info)

        return sources

    def _add_citations(self, response: str, context_chunks: List[Dict]) -> str:
        """
        Add source citations to the response.

        Args:
            response: Generated response text
            context_chunks: Context chunks used

        Returns:
            Response with citations appended
        """
        if not context_chunks:
            return response

        sources = self._extract_sources(context_chunks)
        if not sources:
            return response

        # Build citations section
        citations = ["\n\nSources:"]
        for source in sources:
            citation = f"- {source['source']}"
            if 'page' in source:
                citation += f" (Page {source['page']})"
            if 'section' in source:
                citation += f" (Section: {source['section']})"
            citations.append(citation)

        return response + '\n'.join(citations)

    def _post_process(self, response: str, context_chunks: List[Dict]) -> str:
        """
        Post-process the LLM response.

        Args:
            response: Raw LLM response
            context_chunks: Context chunks used

        Returns:
            Cleaned and formatted response
        """
        # Strip whitespace
        response = response.strip()

        # Remove common prefixes that LLM might add
        prefixes_to_remove = [
            "RESPONSE:",
            "Response:",
            "Answer:",
            "ANSWER:",
        ]
        for prefix in prefixes_to_remove:
            if response.startswith(prefix):
                response = response[len(prefix):].strip()

        # Add citations if configured
        if self.add_citations and context_chunks:
            response = self._add_citations(response, context_chunks)

        return response

    def generate(
        self,
        query: str,
        context_chunks: List[Dict],
        template_name: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Generate a response for the given query using retrieved context.

        Args:
            query: User's question
            context_chunks: Retrieved relevant chunks
            template_name: Optional specific template to use

        Returns:
            Dictionary with answer, sources, confidence, and metadata
        """
        logger.info(f"Generating response for query: {query[:50]}...")

        try:
            # Check if we have context
            has_context = bool(context_chunks)

            if not has_context:
                # Use fallback template
                logger.info("No context available, using fallback template")
                prompt = self.prompt_templates.format_prompt("fallback", query=query)
            else:
                # Prepare context string
                context_str = self._prepare_context(context_chunks)

                # Select template
                if not template_name:
                    template_name = self.prompt_templates.select_template(query)
                logger.info(f"Using template: {template_name}")

                # Format prompt
                if template_name == "fallback" or template_name == "clarification":
                    prompt = self.prompt_templates.format_prompt(template_name, query=query)
                else:
                    prompt = self.prompt_templates.format_prompt(
                        template_name,
                        context=context_str,
                        query=query
                    )

            # Get system prompt
            system_prompt = self.prompt_templates.get_system_prompt()

            # Call LLM
            logger.info("Calling LLM...")
            llm_response = self.llm_client.chat(
                user_message=prompt,
                system_prompt=system_prompt
            )

            # Post-process response
            answer = self._post_process(llm_response.content, context_chunks)

            # Calculate confidence
            confidence = self._calculate_confidence(context_chunks)

            # Extract sources
            sources = self._extract_sources(context_chunks) if context_chunks else []

            # Build response object
            result = {
                "answer": answer,
                "sources": sources,
                "confidence": confidence,
                "tokens_used": llm_response.usage.get('total_tokens', 0),
                "model": llm_response.model,
                "timestamp": datetime.now().isoformat(),
                "query": query
            }

            logger.info(f"Response generated successfully. Confidence: {confidence:.2f}")
            return result

        except Exception as e:
            logger.error(f"Error generating response: {e}", exc_info=True)
            return {
                "answer": f"I apologize, but I encountered an error while generating a response: {str(e)}",
                "sources": [],
                "confidence": 0.0,
                "tokens_used": 0,
                "model": "error",
                "timestamp": datetime.now().isoformat(),
                "query": query,
                "error": str(e)
            }

    def generate_with_history(
        self,
        query: str,
        context_chunks: List[Dict],
        history: List[Dict],
        template_name: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Generate response with conversation history (for multi-turn conversations).

        Args:
            query: Current user query
            context_chunks: Retrieved relevant chunks
            history: Conversation history (list of message dicts)
            template_name: Optional specific template to use

        Returns:
            Dictionary with answer, sources, confidence, and metadata
        """
        logger.info(f"Generating response with history for query: {query[:50]}...")

        try:
            # Prepare context
            context_str = self._prepare_context(context_chunks)

            # Format history
            from .prompt_templates import format_history
            history_str = format_history(history)

            # Use conversation template
            prompt = self.prompt_templates.format_prompt(
                "conversation",
                context=context_str,
                history=history_str,
                query=query
            )

            # Get system prompt
            system_prompt = self.prompt_templates.get_system_prompt()

            # Call LLM
            logger.info("Calling LLM with conversation history...")
            llm_response = self.llm_client.chat(
                user_message=prompt,
                system_prompt=system_prompt
            )

            # Post-process
            answer = self._post_process(llm_response.content, context_chunks)

            # Calculate confidence
            confidence = self._calculate_confidence(context_chunks)

            # Extract sources
            sources = self._extract_sources(context_chunks) if context_chunks else []

            result = {
                "answer": answer,
                "sources": sources,
                "confidence": confidence,
                "tokens_used": llm_response.usage.get('total_tokens', 0),
                "model": llm_response.model,
                "timestamp": datetime.now().isoformat(),
                "query": query
            }

            logger.info(f"Response with history generated. Confidence: {confidence:.2f}")
            return result

        except Exception as e:
            logger.error(f"Error generating response with history: {e}", exc_info=True)
            return {
                "answer": f"I apologize, but I encountered an error: {str(e)}",
                "sources": [],
                "confidence": 0.0,
                "tokens_used": 0,
                "model": "error",
                "timestamp": datetime.now().isoformat(),
                "query": query,
                "error": str(e)
            }
