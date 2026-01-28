"""
================================================================================
RAG CHAIN MODULE (MAIN ORCHESTRATOR)
================================================================================
PURPOSE:
    This is the MAIN orchestrator module that ties together all components
    of the RAG system. It handles the complete flow from query intake to
    response generation.

THIS IS THE HEART OF YOUR RAG SYSTEM!

RESPONSIBILITIES:
    - Coordinate the entire RAG pipeline
    - Handle query intake and validation
    - Orchestrate retrieval, context building, and generation
    - Handle fallback scenarios
    - Log all operations for monitoring
    - Return complete response objects

================================================================================
RAG PIPELINE FLOW:
================================================================================

    User Query
         │
         ▼
    ┌─────────────────┐
    │  1. VALIDATE    │ ◄─── Check query validity
    │     QUERY       │
    └────────┬────────┘
             │
             ▼
    ┌─────────────────┐
    │  2. RETRIEVE    │ ◄─── Get relevant documents from vector DB
    │     CONTEXT     │
    └────────┬────────┘
             │
             ▼
    ┌─────────────────┐
    │  3. CHECK       │ ◄─── Enough relevant context found?
    │     RESULTS     │
    └────────┬────────┘
             │
       ┌─────┴─────┐
       ▼           ▼
   [FOUND]     [NOT FOUND]
       │           │
       ▼           ▼
    ┌──────┐   ┌──────────┐
    │BUILD │   │ FALLBACK │
    │PROMPT│   │ HANDLER  │
    └──┬───┘   └────┬─────┘
       │            │
       ▼            │
    ┌──────┐        │
    │ LLM  │        │
    │CALL  │        │
    └──┬───┘        │
       │            │
       └────────────┘
             │
             ▼
    ┌─────────────────┐
    │  4. RETURN      │
    │     RESPONSE    │
    └─────────────────┘

"""

# IMPLEMENTATION

from typing import Dict, List, Tuple, Optional
from datetime import datetime
import logging
import time
import yaml
from pathlib import Path

# Import RAG components
from .context_builder import ContextBuilder
from .fallback_handler import FallbackHandler, FallbackReason
from retriever.retriever import Retriever
from llm.llm_client import LLMClient, LLMConfig
from llm.prompt_templates import PromptTemplates
from llm.response_generator import ResponseGenerator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RAGChain:
    """Main orchestrator for the RAG pipeline."""

    def __init__(self, config_path: str = "config/config.yaml"):
        self.logger = logging.getLogger(__name__)
        self.logger.info("Initializing RAG Chain...")

        # Load configuration
        self.config = self._load_config(config_path)

        # Initialize all components
        self._initialize_components()

        self.logger.info("RAG Chain initialized successfully!")

    def _load_config(self, config_path: str) -> Dict:
        config_file = Path(config_path)

        if not config_file.exists():
            self.logger.warning(f"Config file not found: {config_path}. Using defaults.")
            return self._get_default_config()

        try:
            with open(config_file, 'r') as f:
                config = yaml.safe_load(f)
            self.logger.info(f"Loaded configuration from {config_path}")
            return config
        except Exception as e:
            self.logger.error(f"Error loading config: {e}. Using defaults.")
            return self._get_default_config()

    def _get_default_config(self) -> Dict:
        """Get default configuration."""
        return {
            'retriever': {
                'top_k': 5,
                'relevance_threshold': 0.5
            },
            'context_builder': {
                'max_tokens': 2000,
                'include_source': True,
                'dedup_threshold': 0.9
            },
            'response_generator': {
                'max_context_tokens': 2000,
                'add_citations': True,
                'max_chunks': 5
            },
            'fallback_handler': {
                'escalation_enabled': True,
                'relevance_threshold': 0.5
            },
            'llm': {
                'model': 'gpt-4o-mini',
                'temperature': 0.7,
                'max_tokens': 1024
            }
        }

    def _initialize_components(self) -> None:
        """Initialize all RAG components."""
        try:
            # Initialize Retriever
            self.logger.info("Initializing Retriever...")
            retriever_config = self.config.get('retriever', {})
            self.retriever = Retriever(
                collection_name=retriever_config.get('collection_name', 'customer_support_docs'),
                persist_directory=retriever_config.get('persist_directory', 'embeddings/vector_store/chromadb')
            )

            # Initialize LLM Client
            self.logger.info("Initializing LLM Client...")
            llm_config_dict = self.config.get('llm', {})
            llm_config = LLMConfig(
                model=llm_config_dict.get('model', 'gpt-4o-mini'),
                temperature=llm_config_dict.get('temperature', 0.7),
                max_tokens=llm_config_dict.get('max_tokens', 1024)
            )
            self.llm_client = LLMClient(llm_config)

            # Initialize Prompt Templates
            self.logger.info("Initializing Prompt Templates...")
            self.prompt_templates = PromptTemplates()

            # Initialize Response Generator
            self.logger.info("Initializing Response Generator...")
            response_config = self.config.get('response_generator', {})
            self.response_generator = ResponseGenerator(
                llm_client=self.llm_client,
                prompt_templates=self.prompt_templates,
                config=response_config
            )

            # Initialize Context Builder
            self.logger.info("Initializing Context Builder...")
            context_config = self.config.get('context_builder', {})
            self.context_builder = ContextBuilder(context_config)

            # Initialize Fallback Handler
            self.logger.info("Initializing Fallback Handler...")
            fallback_config = self.config.get('fallback_handler', {})
            self.fallback_handler = FallbackHandler(fallback_config)

        except Exception as e:
            self.logger.error(f"Error initializing components: {e}", exc_info=True)
            raise

    def _validate_query(self, query: str) -> Tuple[bool, str, Optional[str]]:
        """
        Validate and preprocess the user query.

        Args:
            query: User's query string

        Returns:
            Tuple of (is_valid, cleaned_query, error_message)
        """
        # Check if empty
        if not query or not query.strip():
            return (False, "", "Query cannot be empty")

        # Clean query
        cleaned_query = query.strip()

        # Check length
        if len(cleaned_query) > 1000:
            return (False, "", "Query is too long (max 1000 characters)")

        # Check if only special characters
        if not any(c.isalnum() for c in cleaned_query):
            return (False, "", "Query must contain alphanumeric characters")

        return (True, cleaned_query, None)

    def _check_retrieval_results(self, results: List[Dict]) -> Tuple[bool, str]:
        """
        Check if retrieval results are adequate for answering.

        Args:
            results: List of retrieval results

        Returns:
            Tuple of (is_adequate, reason)
        """
        # Check if empty
        if not results:
            return (False, "no_results")

        # Get relevance threshold from config
        threshold = self.config.get('retriever', {}).get('relevance_threshold', 0.5)

        # Check if any result meets threshold
        has_good_result = False
        for result in results:
            score = result.get('score', 0)

            # Handle distance-based scores (smaller is better)
            if 'distance' in result and 'score' not in result:
                distance = result.get('distance', float('inf'))
                score = 1 / (1 + distance)  # Convert to similarity

            if score >= threshold:
                has_good_result = True
                break

        if not has_good_result:
            return (False, "low_relevance")

        return (True, "adequate")

    def _log_query(self, query: str, response: Dict, latency_ms: float) -> None:
        """
        Log query and response for monitoring and analytics.

        Args:
            query: User's query
            response: Response dictionary
            latency_ms: Response latency in milliseconds
        """
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'query': query[:100],  # Truncate for logging
            'status': response.get('status', 'unknown'),
            'confidence': response.get('confidence', 0),
            'num_sources': len(response.get('sources', [])),
            'latency_ms': latency_ms,
            'tokens_used': response.get('tokens_used', 0)
        }

        self.logger.info(f"QUERY PROCESSED: {log_entry}")

    def run(self, query: str) -> Dict:
        """
        Execute the complete RAG pipeline for a query.

        Args:
            query: User's question string

        Returns:
            Dictionary with response, sources, and metadata
        """
        start_time = time.time()

        try:
            # 1. Validate query
            is_valid, cleaned_query, error = self._validate_query(query)
            if not is_valid:
                self.logger.warning(f"Invalid query: {error}")
                return {
                    'status': 'error',
                    'query': query,
                    'answer': None,
                    'error': error,
                    'timestamp': datetime.now().isoformat()
                }

            self.logger.info(f"Processing query: {cleaned_query[:50]}...")

            # 2. Retrieve relevant documents
            retrieval_start = time.time()
            top_k = self.config.get('retriever', {}).get('top_k', 5)
            results = self.retriever.retrieve(cleaned_query, top_k=top_k)
            retrieval_time_ms = (time.time() - retrieval_start) * 1000

            self.logger.info(f"Retrieved {len(results)} documents in {retrieval_time_ms:.0f}ms")

            # 3. Check retrieval results
            is_adequate, reason = self._check_retrieval_results(results)

            if not is_adequate:
                # Handle fallback
                self.logger.info(f"Inadequate results ({reason}), triggering fallback")
                fallback_reason = self.fallback_handler.detect_reason(cleaned_query, results)
                response = self.fallback_handler.handle(cleaned_query, fallback_reason.value, {'results': results})

                # Add timing info
                total_time_ms = (time.time() - start_time) * 1000
                response['metadata'] = {
                    'retrieval_time_ms': retrieval_time_ms,
                    'total_time_ms': total_time_ms
                }

                self._log_query(cleaned_query, response, total_time_ms)
                return response

            # 4. Generate response using LLM
            generation_start = time.time()
            response = self.response_generator.generate(
                query=cleaned_query,
                context_chunks=results
            )
            generation_time_ms = (time.time() - generation_start) * 1000

            # 5. Add metadata
            total_time_ms = (time.time() - start_time) * 1000
            response['status'] = 'success'
            response['metadata'] = {
                'retrieval_time_ms': retrieval_time_ms,
                'generation_time_ms': generation_time_ms,
                'total_time_ms': total_time_ms,
                'tokens_used': response.get('tokens_used', 0)
            }

            # 6. Log and return
            self._log_query(cleaned_query, response, total_time_ms)
            self.logger.info(f"Query completed successfully in {total_time_ms:.0f}ms")

            return response

        except Exception as e:
            self.logger.error(f"Error processing query: {e}", exc_info=True)

            # Return error response
            total_time_ms = (time.time() - start_time) * 1000
            return {
                'status': 'error',
                'query': query,
                'answer': f"I apologize, but I encountered an error: {str(e)}",
                'error': str(e),
                'timestamp': datetime.now().isoformat(),
                'metadata': {
                    'total_time_ms': total_time_ms
                }
            }

    def run_batch(self, queries: List[str]) -> List[Dict]:
        """
        Process multiple queries in batch.

        Args:
            queries: List of query strings

        Returns:
            List of response dictionaries
        """
        self.logger.info(f"Processing batch of {len(queries)} queries...")

        responses = []
        for i, query in enumerate(queries):
            self.logger.info(f"Processing query {i + 1}/{len(queries)}")
            response = self.run(query)
            responses.append(response)

        self.logger.info(f"Batch processing complete: {len(responses)} responses")
        return responses


def create_rag_chain(config_path: str = "config/config.yaml") -> RAGChain:
    """
    Factory function to create configured RAG chain.

    Args:
        config_path: Path to configuration file

    Returns:
        Initialized RAGChain instance
    """
    return RAGChain(config_path)
