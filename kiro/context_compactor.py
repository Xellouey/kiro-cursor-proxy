# -*- coding: utf-8 -*-

"""
Context Compactor - LLM-based conversation summarization.

This module implements intelligent context compaction similar to Claude Code:
- Summarizes old messages while preserving critical information
- Maintains structured "working state" for continuation
- Rehydrates recent context after compaction

Based on Claude Code's compaction system:
https://decodeclaude.com/compaction-deep-dive/
"""

import json
import re
import httpx
from typing import List, Dict, Any, Tuple, Optional
from loguru import logger

# Sensitive data patterns for log sanitization
SENSITIVE_PATTERNS = [
    (r'(api[_-]?key|apikey|secret|password|token|auth|bearer)\s*[=:]\s*["\']?[\w\-\.]+["\']?', r'\1=***REDACTED***'),
    (r'(sk-[a-zA-Z0-9]{20,})', '***API_KEY***'),
    (r'(ghp_[a-zA-Z0-9]{36})', '***GITHUB_TOKEN***'),
    (r'(xox[baprs]-[a-zA-Z0-9\-]+)', '***SLACK_TOKEN***'),
    (r'([a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,})', '***EMAIL***'),
]

_COMPILED_SENSITIVE = [(re.compile(p, re.IGNORECASE), r) for p, r in SENSITIVE_PATTERNS]


def _sanitize_for_log(text: str) -> str:
    """Remove sensitive data from text before logging."""
    if not text:
        return text
    result = text
    for pattern, replacement in _COMPILED_SENSITIVE:
        result = pattern.sub(replacement, result)
    return result


def _sanitize_data(data: dict) -> dict:
    """Recursively sanitize dict values."""
    if not data:
        return data
    result = {}
    for k, v in data.items():
        if isinstance(v, str):
            result[k] = _sanitize_for_log(v)
        elif isinstance(v, dict):
            result[k] = _sanitize_data(v)
        else:
            result[k] = v
    return result

from kiro.config import (
    CONTEXT_AUTO_TRIM,
    CONTEXT_MAX_CHARS,
    CONTEXT_KEEP_RECENT,
    CONTEXT_COMPACTION_THRESHOLD,
    CONTEXT_COMPACTION_MODEL,
)


# Compaction prompt based on Claude Code and Cursor best practices
# Key principles:
# 1. Preserve ALL technical details exactly (file paths, function names, configs)
# 2. Structure as "working state" for seamless continuation
# 3. Focus on what's needed to continue WITHOUT re-asking questions
# 4. Include recent decisions, errors fixed, and next steps
COMPACTION_PROMPT = """You are summarizing a coding conversation to preserve context. Create a comprehensive summary that allows seamless continuation of the work.

CRITICAL: Your summary must capture 90-95% of the important information. Do NOT over-compress.

Structure your summary with these sections:

## User's Goal
What is the user trying to accomplish? What was their original request?

## Current State
- What has been built/changed so far?
- What is working now?
- What is the current status of the task?

## Technical Details (PRESERVE EXACTLY)
- File paths created/modified (exact paths)
- Key code changes made
- Configuration values set (ports, URLs, API keys format, model names)
- Dependencies added
- Commands that were run

## Key Decisions & Approaches
- What technical approaches were chosen?
- Why were they chosen over alternatives?
- What patterns or conventions were established?

## Problems Solved
- What errors/issues occurred?
- How were they fixed?
- What debugging was done?

## Current Context
- What files are being worked on right now?
- What was the last thing discussed?
- Any pending questions or clarifications?

## Next Steps
- What needs to be done next?
- Any incomplete tasks?
- What was the user about to do?

RULES:
- Be COMPREHENSIVE - aim for 3000-6000 characters
- Preserve ALL file paths, function names, variable names, URLs, ports EXACTLY as written
- Include specific error messages and their solutions
- Include code snippets if they are essential
- Do NOT summarize away important technical details
- Write as if briefing a developer who will continue this exact work
- The goal is ZERO information loss on anything that matters for continuing the task

Conversation to summarize:
"""

CONTINUATION_MESSAGE = """[CONVERSATION SUMMARY]

The previous conversation was automatically summarized to manage context size. Below is a comprehensive summary containing all important information from the earlier discussion.

{summary}

---
Continue from where we left off. All technical details, file paths, and decisions from the summary above are accurate and should be treated as established context. Proceed with the next steps or respond to the most recent request without asking the user to repeat information."""


def estimate_message_chars(message: Dict[str, Any]) -> int:
    """Estimate character count of a message."""
    content = message.get("content", "")
    if isinstance(content, list):
        return sum(len(str(c)) for c in content)
    return len(str(content))


def _escape_for_summarization(content: str) -> str:
    """Escape content to prevent prompt injection in summarization.
    
    Escapes role markers that could be used to inject fake messages
    or manipulate the summarization prompt.
    """
    escaped = content.replace("[SYSTEM]", "[SYS-ESC]")
    escaped = escaped.replace("[USER]", "[USR-ESC]")
    escaped = escaped.replace("[ASSISTANT]", "[AST-ESC]")
    escaped = escaped.replace("[UNKNOWN]", "[UNK-ESC]")
    return escaped


import asyncio
from concurrent.futures import ThreadPoolExecutor

_debug_executor = ThreadPoolExecutor(max_workers=1)


def _log_debug_sync(location: str, message: str, data: Dict[str, Any], hypothesis_id: str = ""):
    """Synchronous debug log write (runs in thread pool)."""
    import time
    log_entry = {
        "sessionId": "3522b1",
        "id": f"log_{int(time.time()*1000)}_{hypothesis_id}",
        "timestamp": int(time.time() * 1000),
        "location": location,
        "message": message,
        "data": _sanitize_data(data),
        "hypothesisId": hypothesis_id
    }
    try:
        with open("/var/.cursor/debug-3522b1.log", "a") as f:
            import json
            f.write(json.dumps(log_entry) + "\n")
    except Exception:
        pass


def _log_debug(location: str, message: str, data: Dict[str, Any], hypothesis_id: str = ""):
    """Non-blocking debug log entry."""
    try:
        loop = asyncio.get_running_loop()
        loop.run_in_executor(_debug_executor, _log_debug_sync, location, message, data, hypothesis_id)
    except RuntimeError:
        # No event loop, call synchronously
        _log_debug_sync(location, message, data, hypothesis_id)


def estimate_total_chars(messages: List[Dict[str, Any]]) -> int:
    """Estimate total character count of all messages."""
    return sum(estimate_message_chars(m) for m in messages)


def should_compact(messages: List[Dict[str, Any]], threshold_percent: float = None) -> bool:
    """
    Check if compaction is needed based on context usage.
    
    Args:
        messages: List of messages
        threshold_percent: Trigger compaction at this percentage of max chars (default from config)
    
    Returns:
        True if compaction should be triggered
    """
    if not CONTEXT_AUTO_TRIM:
        return False
    
    threshold_percent = threshold_percent or CONTEXT_COMPACTION_THRESHOLD
    total_chars = estimate_total_chars(messages)
    threshold = int(CONTEXT_MAX_CHARS * threshold_percent)
    
    # Also check message count - don't compact tiny conversations
    non_system = [m for m in messages if m.get("role") != "system"]
    
    # #region agent log
    _log_debug(
        "context_compactor.py:should_compact",
        "Checking if compaction needed",
        {
            "total_messages": len(messages),
            "non_system_messages": len(non_system),
            "total_chars": total_chars,
            "threshold_chars": threshold,
            "threshold_percent": threshold_percent,
            "max_chars_config": CONTEXT_MAX_CHARS,
            "will_compact": len(non_system) >= 15 and total_chars > threshold
        },
        "B"
    )
    # #endregion
    
    if len(non_system) < 15:
        return False
    
    return total_chars > threshold


async def summarize_messages(
    messages_to_summarize: List[Dict[str, Any]],
    auth_manager,
    http_client: httpx.AsyncClient,
    model: str = None
) -> Optional[str]:
    """
    Use Kiro API to summarize messages.
    
    Args:
        messages_to_summarize: Messages to summarize
        auth_manager: Kiro auth manager for API access
        http_client: HTTP client for requests
        model: Model to use for summarization (default from config)
    
    Returns:
        Summary string or None if failed
    """
    model = model or CONTEXT_COMPACTION_MODEL
    # Build conversation text for summarization with prompt injection protection
    conversation_text = []
    for msg in messages_to_summarize:
        role = msg.get("role", "unknown")
        content = msg.get("content", "")
        if isinstance(content, list):
            content = " ".join(str(c) for c in content)
        
        # Truncate very long messages for summarization
        if len(content) > 5000:
            content = content[:5000] + "... [truncated]"
        
        # Escape content to prevent prompt injection
        escaped_content = _escape_for_summarization(content)
        conversation_text.append(f"[{role.upper()}]: {escaped_content}")
    
    full_conversation = "\n\n".join(conversation_text)
    
    # Limit total size sent for summarization
    if len(full_conversation) > 100000:
        full_conversation = full_conversation[:100000] + "\n\n... [earlier messages truncated]"
    
    logger.info(f"Compacting {len(messages_to_summarize)} messages ({len(full_conversation)} chars) via LLM")
    
    # #region agent log
    import time as _time
    _start_time = _time.time()
    _log_debug(
        "context_compactor.py:summarize_messages:start",
        "Starting LLM summarization",
        {
            "messages_count": len(messages_to_summarize),
            "conversation_chars": len(full_conversation),
            "prompt_chars": len(COMPACTION_PROMPT),
            "total_input_chars": len(COMPACTION_PROMPT) + len(full_conversation),
            "model": model or CONTEXT_COMPACTION_MODEL
        },
        "A"
    )
    # #endregion
    
    try:
        # Get auth token
        token = await auth_manager.get_access_token()
        
        # Build Kiro API request for summarization
        from kiro.config import get_kiro_api_host, REGION
        
        api_url = f"{get_kiro_api_host(REGION)}/generateAssistantResponse"
        
        # Use XML delimiters to clearly separate user content from instructions
        safe_prompt = (
            COMPACTION_PROMPT +
            "\n<conversation_to_summarize>\n" +
            full_conversation +
            "\n</conversation_to_summarize>"
        )
        
        payload = {
            "conversationState": {
                "currentMessage": {
                    "userInputMessage": {
                        "content": safe_prompt
                    }
                },
                "chatTriggerType": "MANUAL",
                "conversationId": "compaction-temp"
            },
            "profileArn": auth_manager.profile_arn
        }
        
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }
        
        # Make request (non-streaming for simplicity)
        response = await http_client.post(
            api_url,
            json=payload,
            headers=headers,
            timeout=60.0
        )
        
        if response.status_code != 200:
            logger.error(f"Compaction API error: {response.status_code}")
            return None
        
        # Parse Kiro binary streaming response
        # Format: binary frames with JSON {"content": "..."} inside
        summary_parts = []
        raw_text = response.text
        
        # Find all content fields in the response
        import re
        import json
        # Match JSON objects containing content field
        pattern = r'\{[^{}]*"content"\s*:\s*"[^"]*(?:\\.[^"]*)*"[^{}]*\}'
        matches = re.findall(pattern, raw_text)
        
        for match in matches:
            # Parse as JSON for proper Unicode handling
            try:
                parsed = json.loads(match)
                if "content" in parsed:
                    summary_parts.append(parsed["content"])
            except (json.JSONDecodeError, ValueError, KeyError):
                # Fallback: extract content manually if JSON parsing fails
                content_match = re.search(r'"content"\s*:\s*"((?:[^"\\]|\\.)*)"', match)
                if content_match:
                    summary_parts.append(content_match.group(1))
        
        summary = "".join(summary_parts)
        
        # #region agent log
        _end_time = _time.time()
        _log_debug(
            "context_compactor.py:summarize_messages:complete",
            "LLM summarization completed",
            {
                "input_chars": len(full_conversation),
                "output_chars": len(summary),
                "compression_ratio": round((1 - len(summary) / len(full_conversation)) * 100, 1) if full_conversation else 0,
                "duration_seconds": round(_end_time - _start_time, 2),
                "summary_preview": summary[:500] if summary else "(empty)",
                "has_sections": {
                    "user_goal": "## User's Goal" in summary or "## User" in summary,
                    "current_state": "## Current State" in summary,
                    "technical_details": "## Technical" in summary,
                    "problems_solved": "## Problems" in summary,
                    "next_steps": "## Next" in summary
                },
                "raw_response_length": len(raw_text),
                "matches_found": len(matches)
            },
            "A"
        )
        # #endregion
        
        if summary and len(summary) > 50:
            logger.info(f"Compaction complete: {len(full_conversation)} -> {len(summary)} chars")
            return summary
        else:
            logger.warning(f"Compaction returned short/empty summary ({len(summary)} chars), raw response length: {len(raw_text)}")
            # Debug: log first 500 chars of response
            logger.debug(f"Raw response sample: {raw_text[:500]}")
            return None
            
    except Exception as e:
        # #region agent log
        _log_debug(
            "context_compactor.py:summarize_messages:error",
            "LLM summarization failed",
            {"error": str(e), "error_type": type(e).__name__},
            "A"
        )
        # #endregion
        logger.error(f"Compaction failed: {e}")
        return None


async def compact_conversation(
    messages: List[Dict[str, Any]],
    auth_manager,
    http_client: httpx.AsyncClient,
    keep_recent: int = None
) -> Tuple[List[Dict[str, Any]], bool, Optional[str]]:
    """
    Compact conversation history using LLM summarization.
    
    This implements Claude Code-style compaction:
    1. Keep system messages
    2. Summarize old messages via LLM
    3. Keep recent messages intact
    4. Add continuation message
    
    Args:
        messages: Full message list
        auth_manager: Kiro auth manager
        http_client: HTTP client
        keep_recent: Number of recent messages to keep (default from config)
    
    Returns:
        Tuple of (compacted_messages, was_compacted, summary)
    """
    keep_recent = keep_recent or CONTEXT_KEEP_RECENT
    
    if not should_compact(messages):
        return messages, False, None
    
    # Separate system messages
    system_messages = [m for m in messages if m.get("role") == "system"]
    conversation = [m for m in messages if m.get("role") != "system"]
    
    if len(conversation) <= keep_recent:
        return messages, False, None
    
    # Split into old (to summarize) and recent (to keep)
    messages_to_summarize = conversation[:-keep_recent]
    recent_messages = conversation[-keep_recent:]
    
    logger.info(
        f"Compaction triggered: {len(conversation)} messages, "
        f"summarizing {len(messages_to_summarize)}, keeping {len(recent_messages)} recent"
    )
    
    # #region agent log
    _log_debug(
        "context_compactor.py:compact_conversation:split",
        "Splitting messages for compaction",
        {
            "total_messages": len(messages),
            "system_messages": len(system_messages),
            "conversation_messages": len(conversation),
            "to_summarize": len(messages_to_summarize),
            "to_keep_recent": len(recent_messages),
            "keep_recent_config": keep_recent,
            "recent_messages_roles": [m.get("role") for m in recent_messages],
            "summarize_chars": sum(estimate_message_chars(m) for m in messages_to_summarize),
            "recent_chars": sum(estimate_message_chars(m) for m in recent_messages)
        },
        "B"
    )
    # #endregion
    
    # Get summary from LLM
    summary = await summarize_messages(
        messages_to_summarize,
        auth_manager,
        http_client
    )
    
    if not summary:
        # Fallback to simple trimming if summarization fails
        logger.warning("LLM summarization failed, falling back to simple trim")
        from kiro.context_trimmer import trim_conversation_history
        trimmed, was_trimmed, num_removed = trim_conversation_history(messages)
        return trimmed, was_trimmed, None  # Return None instead of int for type compatibility
    
    # Build compacted message list
    compacted = []
    
    # 1. System messages first
    compacted.extend(system_messages)
    
    # 2. Compaction summary as user message
    compaction_message = {
        "role": "user",
        "content": CONTINUATION_MESSAGE.format(summary=summary)
    }
    compacted.append(compaction_message)
    
    # 3. Recent messages
    compacted.extend(recent_messages)
    
    old_chars = estimate_total_chars(messages)
    new_chars = estimate_total_chars(compacted)
    
    # #region agent log
    _log_debug(
        "context_compactor.py:compact_conversation:complete",
        "Compaction completed successfully",
        {
            "original_messages": len(messages),
            "compacted_messages": len(compacted),
            "original_chars": old_chars,
            "compacted_chars": new_chars,
            "reduction_percent": round((1 - new_chars/old_chars)*100, 1) if old_chars else 0,
            "summary_length": len(summary),
            "continuation_message_length": len(compaction_message["content"]),
            "final_structure": {
                "system_count": len(system_messages),
                "summary_message": 1,
                "recent_count": len(recent_messages)
            }
        },
        "D"
    )
    # #endregion
    
    logger.info(
        f"Compaction complete: {len(messages)} -> {len(compacted)} messages, "
        f"{old_chars} -> {new_chars} chars ({(1 - new_chars/old_chars)*100:.1f}% reduction)"
    )
    
    return compacted, True, summary


def compact_conversation_sync(
    messages: List[Dict[str, Any]],
    keep_recent: int = None
) -> Tuple[List[Dict[str, Any]], bool, int]:
    """
    Synchronous fallback - simple trimming without LLM.
    
    Used when async compaction is not available.
    """
    from kiro.context_trimmer import trim_conversation_history
    return trim_conversation_history(messages, keep_recent=keep_recent)
