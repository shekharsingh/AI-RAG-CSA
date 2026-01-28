# Interface Module

This module provides two user interfaces for the RAG Customer Support Agent:

## 1. Streamlit Web App (`app.py`)

Interactive chat-style web interface for end users.

### Features
- Real-time chat interface
- Message history with session persistence
- Source document display
- Confidence indicators
- Response time tracking
- Welcome screen with examples

### Running
```bash
# From project root
streamlit run interface/app.py

# With custom port
streamlit run interface/app.py --server.port 8501

# Access at: http://localhost:8501
```

### Usage
1. Open the web interface
2. Type your question about iDRAC or PowerEdge servers
3. View the AI-generated response with sources
4. See confidence scores and response times
5. Clear chat history with sidebar button

## 2. FastAPI REST API (`api_routes.py`)

RESTful API for programmatic access and integration.

### Features
- RESTful endpoints with automatic validation
- Batch query processing
- Health checks
- CORS support
- Request logging middleware
- Auto-generated documentation (Swagger/ReDoc)

### Running
```bash
# From project root
uvicorn interface.api_routes:app --reload --host 0.0.0.0 --port 8000

# Production (with multiple workers)
uvicorn interface.api_routes:app --host 0.0.0.0 --port 8000 --workers 4

# Access at: http://localhost:8000
# Docs at: http://localhost:8000/docs
# ReDoc at: http://localhost:8000/redoc
```

### API Endpoints

#### GET `/`
Root endpoint with API information

#### GET `/health`
Health check endpoint
- Returns status of all components
- Use for monitoring and load balancer health checks

#### POST `/query`
Process a single query
```json
{
  "query": "How do I reset iDRAC using RACADM?",
  "session_id": "optional-session-id",
  "metadata": {}
}
```

Response:
```json
{
  "query": "How do I reset iDRAC using RACADM?",
  "answer": "To reset iDRAC using RACADM...",
  "sources": [...],
  "confidence": 0.85,
  "timestamp": "2024-01-28T10:30:00",
  "status": "success",
  "metadata": {...}
}
```

#### POST `/query/batch`
Process multiple queries (max 50)
```json
{
  "queries": [
    "What is iDRAC?",
    "How do I update firmware?"
  ],
  "session_id": "optional-session-id"
}
```

#### GET `/sources`
List available source documents

#### GET `/stats`
Get API usage statistics

### Testing with curl
```bash
# Health check
curl http://localhost:8000/health

# Query
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is iDRAC?"}'

# Batch query
curl -X POST http://localhost:8000/query/batch \
  -H "Content-Type: application/json" \
  -d '{"queries": ["What is iDRAC?", "How do I reset it?"]}'
```

### Testing with Python
```python
import requests

# Single query
response = requests.post(
    "http://localhost:8000/query",
    json={"query": "What is iDRAC?"}
)
print(response.json())

# Batch query
response = requests.post(
    "http://localhost:8000/query/batch",
    json={
        "queries": [
            "What is iDRAC?",
            "How do I reset it?"
        ]
    }
)
print(response.json())
```

## Dependencies

Install required packages:
```bash
pip install streamlit fastapi uvicorn pydantic
```

## Configuration

Both interfaces automatically load the RAG system using `config/config.yaml`.

To modify settings:
1. Edit `config/config.yaml` for RAG configuration
2. Restart the interface

## Deployment

### Streamlit
```bash
# Using Docker
docker run -p 8501:8501 -v $(pwd):/app streamlit-app

# Using cloud platforms
# Streamlit Cloud, Heroku, AWS, etc.
```

### FastAPI
```bash
# Using Docker
docker run -p 8000:8000 -v $(pwd):/app fastapi-app

# Using Gunicorn (production)
gunicorn interface.api_routes:app -w 4 -k uvicorn.workers.UvicornWorker

# Using cloud platforms
# AWS Lambda, Google Cloud Run, Azure, etc.
```

## Troubleshooting

### "RAG system not initialized"
- Check that vector database is populated (run embeddings first)
- Verify config/config.yaml exists and is valid
- Check logs for initialization errors

### Port already in use
- Change port in run command
- Kill existing process: `lsof -ti:8000 | xargs kill`

### CORS errors (API)
- Adjust CORS settings in api_routes.py
- Add your frontend origin to `allow_origins`

## Architecture

```
User Request
     │
     ▼
Interface (Streamlit/FastAPI)
     │
     ▼
RAG Chain
     │
     ├──> Retriever → Vector DB
     │
     ├──> LLM Client → OpenAI
     │
     └──> Response Generator
     │
     ▼
Response to User
```

## Next Steps

1. **Customize UI**: Modify colors, logos, layout in app.py
2. **Add Auth**: Implement authentication for production
3. **Add Analytics**: Track usage, popular queries
4. **Rate Limiting**: Add rate limiting to API
5. **Caching**: Cache common queries for faster response
