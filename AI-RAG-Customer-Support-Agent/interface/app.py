"""
================================================================================
STREAMLIT WEB APPLICATION
================================================================================
Interactive web interface for the RAG customer support agent.
"""

import streamlit as st
import sys
import os
from pathlib import Path
from typing import Dict, List
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from rag_pipeline import RAGChain

# Page configuration - MUST BE FIRST
st.set_page_config(
    page_title="Dell iDRAC Support Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


@st.cache_resource
def load_rag_chain():
    """
    Load and cache the RAG chain.

    This is cached to avoid reloading on every interaction.
    """
    try:
        config_path = os.path.join(project_root, "config", "config.yaml")
        rag = RAGChain(config_path)
        return rag
    except Exception as e:
        st.error(f"Failed to load RAG system: {e}")
        return None


def initialize_session_state():
    """Initialize session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "rag_chain" not in st.session_state:
        st.session_state.rag_chain = load_rag_chain()

    if "last_sources" not in st.session_state:
        st.session_state.last_sources = []


def render_sidebar():
    """Render the sidebar with controls and information."""
    with st.sidebar:
        st.title("🤖 Dell iDRAC Support")
        st.markdown("---")

        # About section
        st.markdown("### About")
        st.markdown(
            """
            This AI assistant helps answer questions about:
            - Dell iDRAC configuration
            - PowerEdge server management
            - RACADM commands
            - Troubleshooting and error codes
            - Firmware updates
            - Remote access features

            The assistant uses official Dell documentation to provide
            accurate, grounded answers.
            """
        )

        st.markdown("---")

        # System status
        st.markdown("### System Status")
        if st.session_state.rag_chain:
            st.success("✓ RAG System: Ready")
        else:
            st.error("✗ RAG System: Not initialized")

        st.markdown("---")

        # Clear chat button
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.session_state.last_sources = []
            st.rerun()

        # Display sources from last response
        if st.session_state.last_sources:
            st.markdown("---")
            st.markdown("### 📚 Sources Used")
            for i, source in enumerate(st.session_state.last_sources[:5], 1):
                source_name = source.get('source', 'Unknown')
                # Extract just the filename
                if '/' in source_name or '\\' in source_name:
                    source_name = Path(source_name).name
                st.markdown(f"{i}. `{source_name}`")

        st.markdown("---")

        # Statistics
        if st.session_state.messages:
            st.markdown("### 📊 Session Stats")
            user_msgs = len([m for m in st.session_state.messages if m["role"] == "user"])
            st.metric("Questions Asked", user_msgs)


def display_chat_history():
    """Display all messages in the chat history."""
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            # Show additional info for assistant messages
            if message["role"] == "assistant":
                # Show confidence if available
                if "confidence" in message and message["confidence"] > 0:
                    confidence = message["confidence"]
                    if confidence > 0.7:
                        color = "green"
                        label = "High"
                    elif confidence > 0.4:
                        color = "orange"
                        label = "Medium"
                    else:
                        color = "red"
                        label = "Low"

                    st.caption(f"Confidence: :{color}[{label} ({confidence:.0%})]")

                # Show status
                if "status" in message:
                    status = message["status"]
                    if status == "fallback":
                        st.info("ℹ️ This query triggered fallback handling. Try rephrasing for better results.")


def get_rag_response(query: str) -> Dict:
    """
    Get response from RAG pipeline.

    Args:
        query: User's question

    Returns:
        Response dictionary
    """
    try:
        rag_chain = st.session_state.rag_chain

        if rag_chain is None:
            return {
                "answer": "Sorry, the RAG system is not properly initialized. Please check the logs.",
                "confidence": 0,
                "sources": [],
                "status": "error"
            }

        # Run the query through RAG pipeline
        response = rag_chain.run(query)

        return response

    except Exception as e:
        st.error(f"Error processing query: {e}")
        return {
            "answer": f"I apologize, but I encountered an error: {str(e)}",
            "confidence": 0,
            "sources": [],
            "status": "error",
            "error": str(e)
        }


def handle_user_input():
    """Handle new user input from chat."""
    # Chat input at bottom of page
    if prompt := st.chat_input("Ask me about iDRAC, RACADM, or PowerEdge servers..."):
        # Add user message to history
        st.session_state.messages.append({
            "role": "user",
            "content": prompt,
            "timestamp": datetime.now().isoformat()
        })

        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)

        # Get response from RAG
        with st.chat_message("assistant"):
            with st.spinner("Searching documentation and generating response..."):
                response = get_rag_response(prompt)

            # Display response
            answer = response.get("answer", "No answer generated.")
            st.markdown(answer)

            # Show confidence
            confidence = response.get("confidence", 0)
            if confidence > 0:
                if confidence > 0.7:
                    color = "green"
                    label = "High"
                elif confidence > 0.4:
                    color = "orange"
                    label = "Medium"
                else:
                    color = "red"
                    label = "Low"

                st.caption(f"Confidence: :{color}[{label} ({confidence:.0%})]")

            # Show status
            status = response.get("status", "unknown")
            if status == "fallback":
                st.info("ℹ️ This query triggered fallback handling. Try rephrasing for better results.")

            # Show latency if available
            metadata = response.get("metadata", {})
            if "total_time_ms" in metadata:
                latency = metadata["total_time_ms"]
                st.caption(f"⏱️ Response time: {latency:.0f}ms")

        # Add assistant message to history
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "confidence": confidence,
            "sources": response.get("sources", []),
            "status": status,
            "timestamp": datetime.now().isoformat()
        })

        # Store sources for sidebar
        sources = response.get("sources", [])
        if sources:
            st.session_state.last_sources = sources


def render_welcome_message():
    """Render welcome message when chat is empty."""
    if not st.session_state.messages:
        st.markdown("""
        ### 👋 Welcome to Dell iDRAC Support Assistant

        I can help you with:
        - **iDRAC Configuration**: Settings, network, users, alerts
        - **RACADM Commands**: Syntax, examples, troubleshooting
        - **Error Codes**: Explanations and solutions
        - **Firmware Updates**: Procedures and best practices
        - **Remote Management**: Virtual console, media, power control
        - **Server Lifecycle**: Deployment, maintenance, diagnostics

        **Example questions:**
        - "How do I reset iDRAC using RACADM?"
        - "What does error code PSU0001 mean?"
        - "How do I configure network settings in iDRAC?"
        - "What is the difference between iDRAC9 and iDRAC10?"

        Type your question below to get started! 👇
        """)


def main():
    """Main function to run the Streamlit app."""
    # Initialize
    initialize_session_state()

    # Sidebar
    render_sidebar()

    # Main content
    st.title("🖥️ Dell iDRAC Customer Support Assistant")
    st.markdown("Get expert help with Dell iDRAC and PowerEdge server management")
    st.markdown("---")

    # Welcome message or chat history
    render_welcome_message()
    display_chat_history()

    # Chat input
    handle_user_input()

    # Footer
    st.markdown("---")
    st.caption("Powered by RAG (Retrieval-Augmented Generation) • Built with Claude Code")


if __name__ == "__main__":
    main()
