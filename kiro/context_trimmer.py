# -*- coding: utf-8 -*-

"""
Context trimmer for managing conversation history size.

This module provides automatic trimming of conversation history to prevent
context overflow errors. It uses a sliding window approach that:
- Always keeps the system prompt
- Always keeps the most recent N messages
- Trims older messages when limits are exceeded
- Adds a summary notice about trimmed content
"""

from typing import List, Dict, Any, Tuple
from loguru import logger

from kiro.config import (
    CONTEXT_AUTO_TRIM,
    CONTEXT_MAX_CHARS,
    CONTEXT_KEEP_RECENT,
)


def estimate_message_size(message: Dict[str, Any]) -> int:
    """Estimate the character size of a message."""
    content = message.get("content", "")
    if isinstance(content, list):
        return sum(len(str(c)) for c in content)
    return len(str(content))


def trim_conversation_history(
    messages: List[Dict[str, Any]],
    max_chars: int = None,
    keep_recent: int = None,
) -> Tuple[List[Dict[str, Any]], bool, int]:
    """
    Trim conversation history to stay within limits (simple fallback).
    
    Args:
        messages: List of messages in OpenAI format
        max_chars: Maximum total characters (default from config)
        keep_recent: Number of recent messages to always keep (default from config)
    
    Returns:
        Tuple of (trimmed_messages, was_trimmed, num_trimmed)
    """
    if not CONTEXT_AUTO_TRIM:
        return messages, False, 0
    
    # Use config defaults if not specified
    max_chars = max_chars or CONTEXT_MAX_CHARS
    keep_recent = keep_recent or CONTEXT_KEEP_RECENT
    
    if not messages:
        return messages, False, 0
    
    original_count = len(messages)
    
    # Separate system messages from conversation
    system_messages = []
    conversation = []
    
    for msg in messages:
        if msg.get("role") == "system":
            system_messages.append(msg)
        else:
            conversation.append(msg)
    
    # If conversation is small enough, no trimming needed
    total_chars = sum(estimate_message_size(m) for m in messages)
    
    if total_chars <= max_chars:
        return messages, False, 0
    
    logger.debug(
        f"Context trimming triggered: {len(conversation)} messages, {total_chars} chars "
        f"(limit: {max_chars} chars)"
    )
    
    # Always keep the most recent messages
    if len(conversation) <= keep_recent:
        # Not enough messages to trim
        return messages, False, 0
    
    # Split into old and recent
    recent_messages = conversation[-keep_recent:]
    old_messages = conversation[:-keep_recent]
    
    # Calculate how much we need to trim
    recent_chars = sum(estimate_message_size(m) for m in recent_messages)
    system_chars = sum(estimate_message_size(m) for m in system_messages)
    available_chars = max_chars - recent_chars - system_chars - 500  # Reserve for summary notice
    
    # Keep old messages that fit within limits
    kept_old = []
    kept_chars = 0
    
    # Start from the most recent old messages (they're more relevant)
    for msg in reversed(old_messages):
        msg_size = estimate_message_size(msg)
        if kept_chars + msg_size <= available_chars:
            kept_old.insert(0, msg)
            kept_chars += msg_size
        else:
            break
    
    num_trimmed = len(old_messages) - len(kept_old)
    
    if num_trimmed == 0:
        return messages, False, 0
    
    # Create summary notice about trimmed content
    summary_notice = {
        "role": "user",
        "content": f"[System: {num_trimmed} earlier messages were trimmed to manage context size. The conversation continues from the remaining context.]"
    }
    
    # Reconstruct message list
    trimmed_messages = system_messages + [summary_notice] + kept_old + recent_messages
    
    logger.info(
        f"Context trimmed: {original_count} -> {len(trimmed_messages)} messages "
        f"({num_trimmed} removed, keeping {keep_recent} recent + {len(kept_old)} older)"
    )
    
    return trimmed_messages, True, num_trimmed


def should_trim_context(messages: List[Dict[str, Any]]) -> bool:
    """
    Check if context trimming is needed.
    
    Args:
        messages: List of messages
    
    Returns:
        True if trimming is recommended
    """
    if not CONTEXT_AUTO_TRIM:
        return False
    
    total_chars = sum(estimate_message_size(m) for m in messages)
    
    return total_chars > CONTEXT_MAX_CHARS
