"""
================================================================================
FALLBACK HANDLER MODULE
================================================================================
PURPOSE:
    This module handles scenarios where the RAG system cannot provide a
    grounded answer. It ensures graceful degradation and proper user
    communication when context retrieval fails.

FALLBACK SCENARIOS:
    1. NO_CONTEXT: No relevant documents found in vector DB
    2. LOW_RELEVANCE: Documents found but relevance scores too low
    3. OUT_OF_SCOPE: Query is outside the knowledge domain
    4. AMBIGUOUS: Query is too vague or unclear
    5. ERROR: System error during processing

================================================================================
WHY FALLBACK HANDLING IS CRITICAL:
================================================================================
- Without proper fallback, LLM will HALLUCINATE answers
- Users need clear communication when system can't help
- Escalation to human agents must be smooth
- Analytics on fallbacks help improve the knowledge base

"""

# IMPLEMENTATION

from typing import Dict, List, Optional
from enum import Enum
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FallbackReason(Enum):
    """Enumeration of all fallback scenarios."""
    NO_CONTEXT = "no_context"
    LOW_RELEVANCE = "low_relevance"
    OUT_OF_SCOPE = "out_of_scope"
    AMBIGUOUS = "ambiguous"
    SYSTEM_ERROR = "system_error"
    RATE_LIMITED = "rate_limited"


# Define fallback response templates
FALLBACK_RESPONSES = {
    FallbackReason.NO_CONTEXT: '''I apologize, but I couldn't find specific information about your query in the Dell iDRAC and server management documentation.

This might be because:
- The topic isn't covered in our current documentation
- The question needs to be phrased differently

For further assistance, please:
- Try rephrasing your question with more specific details
- Contact Dell ProSupport at 1-800-945-3355
- Visit Dell's online support portal at dell.com/support

Is there another iDRAC or server management topic I can help you with?''',

    FallbackReason.LOW_RELEVANCE: '''I found some related information, but I'm not confident it directly answers your question about iDRAC or server management.

To ensure I give you accurate information, I'd recommend:
- Rephrasing your question with more specific details (e.g., iDRAC version, server model, specific error codes)
- Contacting Dell ProSupport at 1-800-945-3355 for personalized assistance

Is there anything else related to iDRAC configuration or troubleshooting I can help you with?''',

    FallbackReason.OUT_OF_SCOPE: '''I apologize, but that question appears to be outside my area of expertise. I specialize in Dell iDRAC (Integrated Dell Remote Access Controller) and PowerEdge server management.

I can help you with:
- iDRAC9 and iDRAC10 configuration
- RACADM commands
- Server error codes and diagnostics
- Firmware updates and lifecycle management
- Remote access and virtual console

For questions outside of Dell server management, please contact:
- Dell ProSupport at 1-800-945-3355
- Visit dell.com/support for other Dell products

Would you like to ask about any of these iDRAC topics instead?''',

    FallbackReason.AMBIGUOUS: '''Your question needs a bit more clarification for me to provide accurate Dell iDRAC documentation.

Could you please specify:
- Which iDRAC version are you using? (iDRAC9 or iDRAC10)
- Which PowerEdge server model? (e.g., R640, R740, R7525)
- Are you using the web interface or RACADM CLI?
- Are you seeing any specific error messages or codes?

This will help me find the most relevant information in the Dell documentation for you.''',

    FallbackReason.SYSTEM_ERROR: '''I apologize, but I encountered a technical issue while processing your query.

Please try:
- Asking your question again
- Rephrasing your question if the issue persists
- Contacting Dell ProSupport at 1-800-945-3355 if you need immediate assistance

Our team has been notified of the issue and will investigate.''',

    FallbackReason.RATE_LIMITED: '''I apologize, but I'm currently experiencing high traffic. Please wait a moment and try your query again.

If you need immediate assistance, please contact Dell ProSupport at 1-800-945-3355.'''
}


class FallbackHandler:
    """Handles fallback scenarios in the RAG pipeline."""

    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize fallback handler.

        Args:
            config: Optional configuration dictionary
        """
        config = config or {}
        self.escalation_enabled = config.get('escalation_enabled', True)
        self.relevance_threshold = config.get('relevance_threshold', 0.5)
        self.ambiguous_word_threshold = config.get('ambiguous_word_threshold', 3)
        self.logger = logging.getLogger(__name__)

        # Load response templates
        self.responses = FALLBACK_RESPONSES.copy()

        # Out-of-scope keywords (non-Dell, non-server topics)
        self.out_of_scope_keywords = [
            'cisco', 'juniper', 'hp', 'hpe', 'lenovo', 'supermicro',
            'capital', 'weather', 'recipe', 'movie', 'song', 'game',
            'python programming', 'javascript', 'java code',
            'meaning of life', 'philosophy', 'religion'
        ]

    def _is_out_of_scope(self, query: str) -> bool:
        """
        Check if query is outside the Dell iDRAC/server support domain.

        Args:
            query: User's query

        Returns:
            True if out of scope, False otherwise
        """
        query_lower = query.lower()

        # Check for obvious out-of-scope patterns
        for keyword in self.out_of_scope_keywords:
            if keyword in query_lower:
                self.logger.info(f"Query flagged as out-of-scope due to keyword: {keyword}")
                return True

        return False

    def _generate_suggestions(self, query: str, reason: FallbackReason) -> List[str]:
        """
        Generate helpful suggestions for the user.

        Args:
            query: User's query
            reason: Fallback reason

        Returns:
            List of suggestion strings
        """
        suggestions = []

        if reason == FallbackReason.NO_CONTEXT:
            suggestions = [
                "Try rephrasing your question with more details",
                "Specify your iDRAC version (iDRAC9 or iDRAC10)",
                "Include your PowerEdge server model",
                "Ask about RACADM commands, error codes, or configuration topics"
            ]
        elif reason == FallbackReason.LOW_RELEVANCE:
            suggestions = [
                "Be more specific about your iDRAC version and server model",
                "Include any error codes or messages you're seeing",
                "Specify whether you're using web interface or RACADM CLI"
            ]
        elif reason == FallbackReason.OUT_OF_SCOPE:
            suggestions = [
                "Ask about iDRAC configuration and troubleshooting",
                "Ask about RACADM command syntax and usage",
                "Ask about server error codes and diagnostics",
                "Ask about firmware updates and lifecycle management"
            ]
        elif reason == FallbackReason.AMBIGUOUS:
            suggestions = [
                "Provide more details about what you're trying to accomplish",
                "Specify your hardware and software versions",
                "Include any error messages or symptoms you're experiencing"
            ]

        return suggestions

    def _log_fallback(self, query: str, reason: FallbackReason, context: Optional[Dict] = None) -> None:
        """
        Log fallback event for analytics.

        Args:
            query: User's query
            reason: Fallback reason
            context: Optional context information
        """
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'query': query,
            'fallback_reason': reason.value,
            'context': context
        }

        self.logger.info(f"FALLBACK: {reason.value} - Query: '{query[:50]}...'")
        self.logger.debug(f"Fallback details: {log_entry}")

    def detect_reason(self, query: str, retrieval_results: List[Dict]) -> FallbackReason:
        """
        Automatically detect the fallback reason based on results.

        Args:
            query: User's query
            retrieval_results: Results from retriever

        Returns:
            FallbackReason enum value
        """
        # Check if query is ambiguous
        if len(query.split()) <= self.ambiguous_word_threshold and '?' not in query:
            return FallbackReason.AMBIGUOUS

        # Check if out of scope
        if self._is_out_of_scope(query):
            return FallbackReason.OUT_OF_SCOPE

        # Check if no results
        if not retrieval_results:
            return FallbackReason.NO_CONTEXT

        # Check if low relevance
        # Get highest score
        max_score = 0
        for result in retrieval_results:
            score = result.get('score', 0)
            if 'distance' in result:
                # Convert distance to similarity score
                score = 1 / (1 + result.get('distance', float('inf')))
            max_score = max(max_score, score)

        if max_score < self.relevance_threshold:
            return FallbackReason.LOW_RELEVANCE

        # Default to no context
        return FallbackReason.NO_CONTEXT

    def handle(self, query: str, reason: str, context: Optional[Dict] = None) -> Dict:
        """
        Handle a fallback scenario and return appropriate response.

        Args:
            query: User's original query
            reason: Fallback reason (string or FallbackReason)
            context: Optional context information

        Returns:
            Dictionary with fallback response
        """
        # Convert string reason to enum if necessary
        if isinstance(reason, str):
            try:
                reason_enum = FallbackReason(reason)
            except ValueError:
                self.logger.warning(f"Invalid fallback reason: {reason}. Using NO_CONTEXT.")
                reason_enum = FallbackReason.NO_CONTEXT
        else:
            reason_enum = reason

        # Get response template
        answer = self.responses.get(reason_enum, self.responses[FallbackReason.NO_CONTEXT])

        # Generate suggestions
        suggestions = self._generate_suggestions(query, reason_enum)

        # Log the fallback
        self._log_fallback(query, reason_enum, context)

        # Build response object
        response = {
            'status': 'fallback',
            'query': query,
            'answer': answer,
            'fallback_reason': reason_enum.value,
            'suggestions': suggestions,
            'escalation_offered': self.escalation_enabled,
            'timestamp': datetime.now().isoformat()
        }

        if self.escalation_enabled:
            response['escalation_contact'] = self.get_escalation_message()

        return response

    def get_escalation_message(self) -> str:
        """
        Get human escalation contact information.

        Returns:
            Escalation contact string
        """
        return "Dell ProSupport: 1-800-945-3355 or visit dell.com/support"
