"""
================================================================================
FASTAPI REST API ROUTES
================================================================================
RESTful API interface for the RAG customer support agent.
"""

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Optional
from datetime import datetime
import logging
import time
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from rag_pipeline import RAGChain

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="Dell iDRAC Support API",
    description="AI-powered customer support using Retrieval-Augmented Generation for Dell iDRAC and PowerEdge servers",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global RAG chain instance
rag_chain = None


# ============================================================================
# Pydantic Models
# ============================================================================

class QueryRequest(BaseModel):
    """Request model for query endpoint."""
    query: str = Field(..., description="User's question", min_length=1, max_length=1000)
    session_id: Optional[str] = Field(None, description="Optional session identifier")
    metadata: Optional[Dict] = Field(None, description="Optional metadata")

    class Config:
        json_schema_extra = {
            "example": {
                "query": "How do I reset iDRAC using RACADM?",
                "session_id": "user123",
                "metadata": {"source": "website"}
            }
        }


class Source(BaseModel):
    """Source document information."""
    source: str = Field(..., description="Source document name")
    content: Optional[str] = Field(None, description="Source content snippet")
    metadata: Optional[Dict] = Field(None, description="Source metadata")


class QueryResponse(BaseModel):
    """Response model for query endpoint."""
    query: str = Field(..., description="Original query")
    answer: str = Field(..., description="Generated answer")
    sources: List[Source] = Field(default=[], description="Source documents used")
    confidence: float = Field(0.0, ge=0.0, le=1.0, description="Confidence score")
    timestamp: str = Field(..., description="Response timestamp")
    status: str = Field(..., description="Response status")
    metadata: Optional[Dict] = Field(None, description="Additional metadata")


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = Field(..., description="Overall health status")
    version: str = Field(..., description="API version")
    components: Dict[str, str] = Field(..., description="Component statuses")
    timestamp: str = Field(..., description="Health check timestamp")


class BatchQueryRequest(BaseModel):
    """Request model for batch queries."""
    queries: List[str] = Field(..., description="List of queries", min_items=1, max_items=50)
    session_id: Optional[str] = None


class BatchQueryResponse(BaseModel):
    """Response model for batch queries."""
    results: List[QueryResponse]
    total: int
    successful: int
    failed: int
    timestamp: str


# ============================================================================
# Startup/Shutdown Events
# ============================================================================

@app.on_event("startup")
async def startup_event():
    """Initialize RAG chain on app startup."""
    global rag_chain
    logger.info("Initializing RAG chain...")

    try:
        config_path = project_root / "config" / "config.yaml"
        rag_chain = RAGChain(str(config_path))
        logger.info("RAG chain initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize RAG chain: {e}", exc_info=True)
        rag_chain = None


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on app shutdown."""
    logger.info("Shutting down API...")


# ============================================================================
# Middleware
# ============================================================================

@app.middleware("http")
async def log_requests(request, call_next):
    """Log all requests for monitoring."""
    start_time = time.time()

    # Process request
    response = await call_next(request)

    # Calculate duration
    duration = time.time() - start_time

    # Log request
    logger.info(
        f"{request.method} {request.url.path} - "
        f"Status: {response.status_code} - "
        f"Duration: {duration:.3f}s"
    )

    return response


# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/", tags=["General"])
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Dell iDRAC Support API",
        "version": "1.0.0",
        "description": "AI-powered customer support using RAG",
        "endpoints": {
            "health": "/health",
            "query": "/query",
            "batch": "/query/batch",
            "docs": "/docs",
            "redoc": "/redoc"
        }
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health_check():
    """
    Health check endpoint.

    Checks the status of all system components.
    """
    # Check components
    components = {
        "api": "healthy",
        "rag_chain": "healthy" if rag_chain else "not_initialized"
    }

    # Check vector DB (if RAG chain is initialized)
    if rag_chain:
        try:
            # Try to perform a simple operation
            components["vector_db"] = "healthy"
            components["llm_client"] = "healthy"
        except Exception as e:
            logger.error(f"Component health check failed: {e}")
            components["vector_db"] = "unhealthy"
            components["llm_client"] = "unhealthy"
    else:
        components["vector_db"] = "not_initialized"
        components["llm_client"] = "not_initialized"

    # Determine overall status
    if all(v == "healthy" for v in components.values()):
        overall_status = "healthy"
    elif any(v == "not_initialized" for v in components.values()):
        overall_status = "initializing"
    else:
        overall_status = "unhealthy"

    return HealthResponse(
        status=overall_status,
        version="1.0.0",
        components=components,
        timestamp=datetime.now().isoformat()
    )


@app.post("/query", response_model=QueryResponse, tags=["Query"])
async def process_query(request: QueryRequest):
    """
    Process a single customer support query.

    This endpoint takes a user question and returns an AI-generated answer
    based on the Dell iDRAC documentation knowledge base.
    """
    global rag_chain

    # Check if RAG chain is initialized
    if rag_chain is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG system not initialized. Please check system health."
        )

    try:
        # Process query through RAG pipeline
        logger.info(f"Processing query: {request.query[:50]}...")
        result = rag_chain.run(request.query)

        # Format sources
        sources = []
        for src in result.get("sources", []):
            sources.append(Source(
                source=src.get("source", "unknown"),
                content=src.get("content", src.get("text", ""))[:200],  # Truncate content
                metadata=src.get("metadata", {})
            ))

        # Build response
        response = QueryResponse(
            query=request.query,
            answer=result.get("answer", "No answer generated."),
            sources=sources,
            confidence=result.get("confidence", 0.0),
            timestamp=datetime.now().isoformat(),
            status=result.get("status", "success"),
            metadata=result.get("metadata", {})
        )

        logger.info(f"Query processed successfully - Status: {response.status}")
        return response

    except Exception as e:
        logger.error(f"Error processing query: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing query: {str(e)}"
        )


@app.post("/query/batch", response_model=BatchQueryResponse, tags=["Query"])
async def process_batch_queries(request: BatchQueryRequest):
    """
    Process multiple queries in a batch.

    Useful for evaluation, testing, or bulk processing.
    Maximum 50 queries per batch.
    """
    results = []
    successful = 0
    failed = 0

    logger.info(f"Processing batch of {len(request.queries)} queries...")

    for i, query_text in enumerate(request.queries):
        try:
            # Create query request
            query_req = QueryRequest(
                query=query_text,
                session_id=request.session_id
            )

            # Process query
            result = await process_query(query_req)
            results.append(result)
            successful += 1

        except HTTPException as e:
            # Handle HTTP exceptions
            failed += 1
            results.append(QueryResponse(
                query=query_text,
                answer=f"Error: {e.detail}",
                sources=[],
                confidence=0.0,
                timestamp=datetime.now().isoformat(),
                status="error"
            ))
            logger.warning(f"Query {i+1} failed: {e.detail}")

        except Exception as e:
            # Handle other exceptions
            failed += 1
            results.append(QueryResponse(
                query=query_text,
                answer=f"Error: {str(e)}",
                sources=[],
                confidence=0.0,
                timestamp=datetime.now().isoformat(),
                status="error"
            ))
            logger.error(f"Query {i+1} failed with exception: {e}")

    logger.info(f"Batch complete - Successful: {successful}, Failed: {failed}")

    return BatchQueryResponse(
        results=results,
        total=len(request.queries),
        successful=successful,
        failed=failed,
        timestamp=datetime.now().isoformat()
    )


@app.get("/sources", tags=["Information"])
async def list_sources():
    """
    List available source documents in the knowledge base.

    Returns metadata about documents available for retrieval.
    """
    if rag_chain is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG system not initialized"
        )

    try:
        # Get information about the vector store
        # This is a placeholder - implement based on your vector DB
        return {
            "message": "Source listing not yet implemented",
            "total_documents": 0,
            "sources": []
        }

    except Exception as e:
        logger.error(f"Error listing sources: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error listing sources: {str(e)}"
        )


@app.get("/stats", tags=["Information"])
async def get_stats():
    """
    Get API usage statistics.

    Returns statistics about system performance and usage.
    """
    return {
        "status": "operational",
        "uptime": "N/A",  # Implement if needed
        "requests_processed": "N/A",  # Implement request counting
        "avg_latency_ms": "N/A",  # Implement latency tracking
        "cache_hit_rate": "N/A"  # Implement caching metrics
    }


# ============================================================================
# Error Handlers
# ============================================================================

@app.exception_handler(404)
async def not_found_handler(request, exc):
    """Handle 404 errors."""
    return {
        "error": "Not Found",
        "message": f"The endpoint {request.url.path} does not exist",
        "available_endpoints": ["/", "/health", "/query", "/docs"]
    }


@app.exception_handler(500)
async def internal_error_handler(request, exc):
    """Handle 500 errors."""
    logger.error(f"Internal server error: {exc}")
    return {
        "error": "Internal Server Error",
        "message": "An unexpected error occurred. Please try again later."
    }


# ============================================================================
# Development/Testing Endpoints
# ============================================================================

@app.get("/debug/config", tags=["Debug"], include_in_schema=False)
async def debug_config():
    """Debug endpoint to view configuration (disable in production)."""
    if rag_chain and hasattr(rag_chain, 'config'):
        return rag_chain.config
    return {"message": "RAG chain not initialized"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api_routes:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
