"""
================================================================================
CREATE EMBEDDINGS MODULE
================================================================================
PURPOSE:
    This module is responsible for converting document chunks into vector
    embeddings and storing them in a vector database (ChromaDB).

WHEN TO RUN:
    - Initially, when setting up the knowledge base
    - Whenever new documents are added to data/raw/
    - After re-processing documents

================================================================================
ALGORITHM OVERVIEW:
================================================================================
1. Load configuration (embedding model, chunk size, database path)
2. Load processed document chunks from data/processed/chunked_documents.json
3. Initialize the embedding model (OpenAI, HuggingFace, or Sentence Transformers)
4. Initialize ChromaDB client and create/get collection
5. For each document chunk:
   a. Generate embedding vector using the embedding model
   b. Prepare metadata (source, page number, chunk_id)
   c. Add to ChromaDB collection
6. Persist the database to disk
7. Log statistics (number of embeddings, time taken)

"""



import json
import os
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import logging

try:
    import chromadb
    from chromadb.config import Settings
except ImportError:
    chromadb = None

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class EmbeddingConfig:
    """Configuration for embedding generation."""
    model_name: str = "all-MiniLM-L6-v2"
    use_openai: bool = False
    batch_size: int = 100
    openai_api_key: Optional[str] = None


class EmbeddingPipeline:
    """Pipeline for generating and storing embeddings in ChromaDB."""

    def __init__(
        self,
        embedding_config: EmbeddingConfig,
        collection_name: str = "customer_support_docs",
        persist_directory: str = "embeddings/vector_store/chromadb"
    ):
        """
        Initialize the embedding pipeline.

        Args:
            embedding_config: Configuration for embedding model
            collection_name: Name of the ChromaDB collection
            persist_directory: Directory to persist the vector database
        """
        self.config = embedding_config
        self.collection_name = collection_name
        self.persist_directory = Path(persist_directory)

        # Create persist directory if it doesn't exist
        self.persist_directory.mkdir(parents=True, exist_ok=True)

        # Initialize embedding model
        self.embedding_model = self._initialize_embedding_model()

        # Initialize ChromaDB
        self.collection = self._initialize_chromadb()

    def _initialize_embedding_model(self):
        """Initialize the embedding model based on configuration."""
        if self.config.use_openai:
            if OpenAI is None:
                raise ImportError("openai package not installed. Install with: pip install openai")
            api_key = self.config.openai_api_key or os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OpenAI API key not found in config or environment")
            return OpenAI(api_key=api_key)
        else:
            if SentenceTransformer is None:
                raise ImportError("sentence-transformers package not installed. Install with: pip install sentence-transformers")
            logger.info(f"Loading embedding model: {self.config.model_name}")
            return SentenceTransformer(self.config.model_name)

    def _initialize_chromadb(self):
        """Initialize ChromaDB client and collection."""
        if chromadb is None:
            raise ImportError("chromadb package not installed. Install with: pip install chromadb")

        logger.info(f"Initializing ChromaDB at {self.persist_directory}")
        client = chromadb.PersistentClient(path=str(self.persist_directory))

        # Create or get collection
        collection = client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )

        logger.info(f"Collection '{self.collection_name}' initialized with {collection.count()} documents")
        return collection

    def get_embedding(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        if self.config.use_openai:
            response = self.embedding_model.embeddings.create(
                model=self.config.model_name,
                input=text
            )
            return response.data[0].embedding
        else:
            return self.embedding_model.encode(text).tolist()

    def get_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a batch of texts."""
        if self.config.use_openai:
            response = self.embedding_model.embeddings.create(
                model=self.config.model_name,
                input=texts
            )
            return [data.embedding for data in response.data]
        else:
            embeddings = self.embedding_model.encode(texts)
            return [emb.tolist() for emb in embeddings]

    def process_chunks(self, chunks_path: str):
        """
        Process document chunks from JSON file and store embeddings.

        Args:
            chunks_path: Path to the chunked documents JSON file
        """
        logger.info(f"Loading chunks from {chunks_path}")

        # Load chunks from JSON
        with open(chunks_path, 'r', encoding='utf-8') as f:
            chunks = json.load(f)

        if not chunks:
            logger.warning("No chunks found in file")
            return

        logger.info(f"Processing {len(chunks)} chunks...")

        # Process in batches
        batch_size = self.config.batch_size
        total_batches = (len(chunks) + batch_size - 1) // batch_size

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            batch_num = i // batch_size + 1

            logger.info(f"Processing batch {batch_num}/{total_batches}")

            # Extract data from chunks
            texts = []
            ids = []
            metadatas = []

            for chunk in batch:
                # Handle different chunk formats
                if isinstance(chunk, dict):
                    # New format from data_processor.py
                    if 'content' in chunk:
                        text = chunk['content']
                        chunk_id = chunk.get('chunk_id', f"chunk_{i}")
                        metadata = chunk.get('metadata', {})
                    # Old format
                    elif 'text' in chunk:
                        text = chunk['text']
                        chunk_id = chunk.get('id', f"chunk_{i}")
                        metadata = {
                            'source': chunk.get('source', ''),
                            'chunk_id': chunk.get('chunk_id', 0)
                        }
                    else:
                        logger.warning(f"Invalid chunk format: {chunk}")
                        continue

                    texts.append(text)
                    ids.append(str(chunk_id))

                    # Ensure all metadata values are strings (ChromaDB requirement)
                    metadata_str = {k: str(v) for k, v in metadata.items()}
                    metadatas.append(metadata_str)

            if not texts:
                continue

            # Generate embeddings
            try:
                embeddings = self.get_embeddings_batch(texts)

                # Add to collection
                self.collection.add(
                    embeddings=embeddings,
                    documents=texts,
                    metadatas=metadatas,
                    ids=ids
                )

                logger.info(f"Added {len(texts)} embeddings to collection")

            except Exception as e:
                logger.error(f"Error processing batch {batch_num}: {e}")
                continue

        # Verify
        final_count = self.collection.count()
        logger.info(f"Embedding creation complete! Total documents in collection: {final_count}")

    def query(self, query_text: str, n_results: int = 5) -> Dict[str, Any]:
        """
        Query the collection for similar documents.

        Args:
            query_text: The query text
            n_results: Number of results to return

        Returns:
            Dictionary with query results
        """
        query_embedding = self.get_embedding(query_text)

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )

        return results


def main():
    """Main function to create embeddings from processed chunks."""
    # Default configuration
    config = EmbeddingConfig(
        model_name="all-MiniLM-L6-v2",
        use_openai=False
    )

    # Initialize pipeline
    pipeline = EmbeddingPipeline(
        embedding_config=config,
        collection_name="customer_support_docs",
        persist_directory="embeddings/vector_store/chromadb"
    )

    # Process chunks
    chunks_path = "data/processed/chunked_documents.json"
    if not os.path.exists(chunks_path):
        logger.error(f"Chunks file not found: {chunks_path}")
        logger.error("Please run data processing first")
        return

    pipeline.process_chunks(chunks_path)


if __name__ == "__main__":
    main()
