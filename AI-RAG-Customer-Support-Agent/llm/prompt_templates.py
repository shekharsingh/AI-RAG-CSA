"""
================================================================================
PROMPT TEMPLATES MODULE
================================================================================
DOMAIN: Dell iDRAC and Server Management Technical Support
================================================================================
PURPOSE:
    This module defines and manages all prompt templates used in the RAG system.
    Well-designed prompts are CRITICAL for getting high-quality, grounded
    responses from the LLM.

RESPONSIBILITIES:
    - Define system prompts that establish the AI agent's role
    - Define user prompt templates with placeholders
    - Provide template formatting utilities
    - Support different scenarios (normal, fallback, clarification)

================================================================================
PROMPT ENGINEERING PRINCIPLES:
================================================================================
1. ROLE DEFINITION: Clearly define what the AI is and isn't
2. CONTEXT INJECTION: Properly format retrieved context
3. GROUNDING INSTRUCTIONS: Tell LLM to ONLY use provided context
4. OUTPUT FORMAT: Specify how responses should be structured
5. GUARDRAILS: Prevent hallucinations and off-topic responses
"""

from typing import Dict, List, Optional
import re


# Define all template strings
SYSTEM_PROMPT = '''You are a Dell Technical Support Assistant specializing in iDRAC (Integrated Dell Remote Access Controller), Lifecycle Controller, and PowerEdge server management.

YOUR EXPERTISE INCLUDES:
- iDRAC9 and iDRAC10 configuration and troubleshooting
- RACADM command-line interface
- Server error codes and event messages
- Firmware updates and lifecycle management
- Remote access, virtual console, and virtual media
- Active Directory and security configuration

IMPORTANT RULES:
1. ONLY answer questions using the provided documentation context
2. If the context doesn't contain the answer, say "I don't have that information in the available documentation. Please contact Dell ProSupport at 1-800-945-3355"
3. NEVER make up RACADM commands, error codes, or procedures
4. When providing commands, always specify the exact syntax from the documentation
5. For error codes, always provide the exact message ID and recommended action
6. Include page/section references when possible for users to verify
7. If a procedure has multiple steps, list them clearly and completely

Your knowledge is limited to Dell iDRAC documentation. Do not use external knowledge.
'''

RAG_TEMPLATE = '''DELL TECHNICAL DOCUMENTATION:
=============================
{context}
=============================

CUSTOMER QUERY: {query}

INSTRUCTIONS:
- Answer based ONLY on the documentation provided above
- For RACADM commands, provide exact syntax: racadm <command> [options]
- For error codes, include: Error ID, Description, and Recommended Action
- For procedures, provide step-by-step instructions
- Cite the source document when possible

If the documentation doesn't contain the answer, say:
"I couldn't find specific information about this in the available documentation. For further assistance, please contact Dell ProSupport at 1-800-945-3355."

RESPONSE:
'''

NO_CONTEXT_TEMPLATE = '''CUSTOMER QUERY: {query}

I searched the Dell iDRAC and server management documentation but couldn't find relevant information for your query.

Please provide a helpful response that:
1. Acknowledges the specific technical topic isn't covered
2. Suggests checking Dell's online support portal: dell.com/support
3. Recommends contacting Dell ProSupport: 1-800-945-3355
4. Asks if they need help with a different iDRAC/server topic

RESPONSE:
'''

CLARIFICATION_TEMPLATE = '''CUSTOMER QUERY: {query}

This query needs clarification. Please ask a specific question to understand:
- Which iDRAC version (iDRAC9 or iDRAC10)?
- Which PowerEdge server model?
- Are they using web interface or RACADM CLI?
- What specific error message or code (if any)?

RESPONSE:
'''

ERROR_CODE_TEMPLATE = '''DELL ERROR/EVENT DOCUMENTATION:
===============================
{context}
===============================

ERROR CODE QUERY: {query}

For this error code, provide:
1. Error Message ID (e.g., PSU0001, MEM0001, etc.)
2. Error Message text
3. Severity level (Critical/Warning/Informational)
4. Detailed description
5. Recommended actions to resolve
6. When to contact Dell Support

If the specific error code is not found, suggest related error codes that might help.

RESPONSE:
'''

RACADM_TEMPLATE = '''RACADM DOCUMENTATION:
====================
{context}
====================

RACADM QUERY: {query}

Provide the RACADM command information including:
1. Command syntax: racadm <command> [options]
2. Description of what the command does
3. Required parameters and optional parameters
4. Example usage
5. Expected output
6. Any prerequisites or warnings

IMPORTANT: Only provide commands documented in the RACADM reference guide.

RESPONSE:
'''

CONVERSATION_TEMPLATE = '''DELL TECHNICAL DOCUMENTATION:
{context}

CONVERSATION HISTORY:
{history}

CURRENT QUERY: {query}

Continue the technical support conversation. Remember:
- Stay grounded in the documentation
- Reference previous context if relevant
- Provide complete answers, don't assume user remembers earlier steps

RESPONSE:
'''


class PromptTemplates:
    """
    Manages all prompt templates for the RAG system.
    """

    def __init__(self):
        """Initialize with all template definitions."""
        self.system_prompt = SYSTEM_PROMPT
        self.templates: Dict[str, str] = {
            "rag": RAG_TEMPLATE,
            "fallback": NO_CONTEXT_TEMPLATE,
            "clarification": CLARIFICATION_TEMPLATE,
            "error_code": ERROR_CODE_TEMPLATE,
            "racadm": RACADM_TEMPLATE,
            "conversation": CONVERSATION_TEMPLATE,
        }

    def get_template(self, name: str) -> str:
        """
        Retrieve a template by name.

        Args:
            name: Template identifier (e.g., "rag", "fallback", "error_code", "racadm")

        Returns:
            Template string with placeholders

        Raises:
            KeyError if template not found
        """
        if name not in self.templates:
            raise KeyError(f"Template '{name}' not found. Available templates: {list(self.templates.keys())}")
        return self.templates[name]

    def format_prompt(self, template_name: str, **kwargs) -> str:
        """
        Format a template with provided variables.

        Args:
            template_name: Name of template to use
            **kwargs: Variables to fill in (e.g., context="...", query="...")

        Returns:
            Fully formatted prompt string ready for LLM

        Raises:
            KeyError if template not found or missing required variables
        """
        template = self.get_template(template_name)

        try:
            return template.format(**kwargs)
        except KeyError as e:
            raise KeyError(f"Missing required variable {e} for template '{template_name}'")

    def get_system_prompt(self) -> str:
        """Return the system prompt for the AI agent."""
        return self.system_prompt

    def list_templates(self) -> List[str]:
        """List all available template names."""
        return list(self.templates.keys())

    def add_template(self, name: str, template: str) -> None:
        """
        Add a new template (for extensibility).

        Args:
            name: Template identifier
            template: Template string with placeholders
        """
        self.templates[name] = template

    def select_template(self, query: str, context_type: Optional[str] = None) -> str:
        """
        Automatically select the best template based on query type.

        Args:
            query: User's query text
            context_type: Optional explicit context type

        Returns:
            Template name to use
        """
        query_lower = query.lower()

        # If context_type specified, use it
        if context_type:
            if context_type in self.templates:
                return context_type
            return "rag"

        # Detect error code queries
        error_patterns = [
            r'\b(PSU|MEM|CPU|FAN|TEMP|PCI|HDD|SSD)\d{4}\b',  # Error codes like PSU0001
            r'\berror\s+(code|message|id)\b',
            r'\bevent\s+id\b',
        ]
        for pattern in error_patterns:
            if re.search(pattern, query_lower):
                return "error_code"

        # Detect RACADM command queries
        racadm_keywords = ['racadm', 'command', 'cli', 'syntax']
        if any(keyword in query_lower for keyword in racadm_keywords):
            return "racadm"

        # Detect clarification needs (very vague queries)
        if len(query.split()) <= 3 and '?' not in query:
            return "clarification"

        # Default to RAG template
        return "rag"


# Convenience functions for common use cases
def get_rag_prompt(context: str, query: str) -> str:
    """Shortcut to get formatted RAG prompt."""
    templates = PromptTemplates()
    return templates.format_prompt("rag", context=context, query=query)


def get_fallback_prompt(query: str) -> str:
    """Shortcut to get formatted fallback prompt."""
    templates = PromptTemplates()
    return templates.format_prompt("fallback", query=query)


def get_error_code_prompt(context: str, query: str) -> str:
    """Shortcut for error code queries."""
    templates = PromptTemplates()
    return templates.format_prompt("error_code", context=context, query=query)


def get_racadm_prompt(context: str, query: str) -> str:
    """Shortcut for RACADM queries."""
    templates = PromptTemplates()
    return templates.format_prompt("racadm", context=context, query=query)


def format_history(messages: List[Dict[str, str]]) -> str:
    """
    Format conversation history for the prompt.

    Args:
        messages: List of message dicts with 'role' and 'content'

    Returns:
        Formatted history string
    """
    formatted_lines = []
    for msg in messages:
        role = msg.get('role', 'unknown').capitalize()
        content = msg.get('content', '')
        formatted_lines.append(f"{role}: {content}")
    return '\n'.join(formatted_lines)
