"""
Interface Module

This module provides user interfaces:
- Streamlit web application for interactive chat
- FastAPI REST API for programmatic access

Key Components:
- app.py: Streamlit chat interface
- api_routes.py: FastAPI REST endpoints

Running the interfaces:
- Streamlit: streamlit run interface/app.py
- FastAPI: uvicorn interface.api_routes:app --reload
"""

from .api_routes import app

__all__ = ['app']
