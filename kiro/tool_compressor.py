# -*- coding: utf-8 -*-

"""
Smart Tool Description Compressor for Kiro Gateway.

This module provides intelligent compression of tool descriptions
that preserves semantic meaning while reducing character count.

Key features:
- Removes redundant phrases and filler words
- Preserves structure (sections, examples, parameters)
- Compresses code examples while keeping them functional
- Removes duplicate information
- Keeps critical instructions and warnings
"""

import re
from typing import List, Tuple, Optional
from loguru import logger


# Redundant phrases that can be safely removed or shortened
REDUNDANT_PHRASES = [
    # Verbose introductions
    (r"This tool is used to\s+", ""),
    (r"This tool allows you to\s+", ""),
    (r"This tool can be used to\s+", ""),
    (r"This tool provides\s+", ""),
    (r"Use this tool to\s+", ""),
    (r"Use this tool when you need to\s+", ""),
    (r"You can use this tool to\s+", ""),
    
    # Verbose explanations
    (r"In order to\s+", "To "),
    (r"It is important to note that\s+", "Note: "),
    (r"Please note that\s+", "Note: "),
    (r"Keep in mind that\s+", "Note: "),
    (r"It should be noted that\s+", "Note: "),
    (r"It is worth mentioning that\s+", ""),
    (r"It is recommended that you\s+", "Recommend: "),
    (r"It is recommended to\s+", "Recommend: "),
    (r"Make sure to\s+", ""),
    (r"Make sure that\s+", "Ensure "),
    (r"Be sure to\s+", ""),
    (r"You should always\s+", "Always "),
    (r"You should\s+", ""),
    (r"You must\s+", "Must "),
    (r"You need to\s+", ""),
    (r"You can\s+", "Can "),
    (r"You may\s+", "May "),
    
    # Filler phrases
    (r"basically\s+", ""),
    (r"essentially\s+", ""),
    (r"actually\s+", ""),
    (r"simply\s+", ""),
    (r"just\s+", ""),
    (r"really\s+", ""),
    (r"very\s+", ""),
    (r"quite\s+", ""),
    (r"rather\s+", ""),
    (r"fairly\s+", ""),
    (r"pretty\s+", ""),
    
    # Verbose connectors
    (r"In addition to this,?\s*", "Also, "),
    (r"In addition,?\s*", "Also, "),
    (r"Additionally,?\s*", "Also, "),
    (r"Furthermore,?\s*", "Also, "),
    (r"Moreover,?\s*", "Also, "),
    (r"However,?\s*", "But "),
    (r"Nevertheless,?\s*", "But "),
    (r"Nonetheless,?\s*", "But "),
    (r"On the other hand,?\s*", "But "),
    (r"As a result,?\s*", "So "),
    (r"Therefore,?\s*", "So "),
    (r"Thus,?\s*", "So "),
    (r"Hence,?\s*", "So "),
    (r"Consequently,?\s*", "So "),
    (r"For example,?\s*", "E.g., "),
    (r"For instance,?\s*", "E.g., "),
    (r"Such as\s+", "e.g. "),
    (r"In other words,?\s*", "I.e., "),
    (r"That is to say,?\s*", "I.e., "),
    
    # Redundant descriptions
    (r"the following\s+", ""),
    (r"as follows:?\s*", ":"),
    (r"listed below:?\s*", ":"),
    (r"shown below:?\s*", ":"),
    (r"described below:?\s*", ":"),
    (r"mentioned above\s*", "above"),
    (r"as mentioned earlier\s*", ""),
    (r"as described above\s*", ""),
    
    # Verbose time/condition phrases
    (r"At this point,?\s*", "Now "),
    (r"At the moment,?\s*", "Now "),
    (r"Currently,?\s*", "Now "),
    (r"In this case,?\s*", "Here "),
    (r"In that case,?\s*", "Then "),
    (r"In most cases,?\s*", "Usually "),
    (r"In some cases,?\s*", "Sometimes "),
    (r"In any case,?\s*", "Anyway "),
    
    # Unnecessary politeness
    (r"Please\s+", ""),
    (r"Kindly\s+", ""),
]

# Patterns for compressing whitespace and formatting
WHITESPACE_PATTERNS = [
    (r"\n{3,}", "\n\n"),  # Multiple newlines to double
    (r"[ \t]{2,}", " "),  # Multiple spaces/tabs to single
    (r"\n[ \t]+", "\n"),  # Leading whitespace after newline
    (r"[ \t]+\n", "\n"),  # Trailing whitespace before newline
    (r"^\s+", ""),  # Leading whitespace
    (r"\s+$", ""),  # Trailing whitespace
]

# Important short comments to preserve (checked case-insensitively)
IMPORTANT_SHORT_COMMENTS = {'todo', 'fixme', 'hack', 'xxx', 'bug', 'note', 'warning', 'danger', 'deprecated', 'important'}

# Patterns for compressing code examples
CODE_COMPRESSION_PATTERNS = [
    # Remove excessive comments in code blocks
    (r"#\s*Example:?\s*\n", ""),
    (r"#\s*Output:?\s*\n", "# Output:\n"),
    (r"#\s*This\s+.*?\n", ""),
    (r"#\s*The\s+.*?\n", ""),
    (r"#\s*Note:?\s*.*?\n", ""),
    
    # Compress JSON examples
    (r'"\$PARAMETER_NAME"', '"param"'),
    (r'"\$PARAMETER_VALUE"', '"value"'),
    (r'"\$FUNCTION_NAME"', '"func"'),
    (r'"\$FUNCTION_NAME2"', '"func2"'),
]

# Section headers to preserve (these are important structural elements)
PRESERVE_SECTIONS = [
    r"^#+\s+",  # Markdown headers
    r"^<[a-z-]+>",  # XML-style tags
    r"^\*\*[^*]+\*\*:?",  # Bold headers
    r"^-\s+",  # List items
    r"^\d+\.\s+",  # Numbered lists
    r"^```",  # Code blocks
    r"^Example",  # Example sections
    r"^Usage",  # Usage sections
    r"^Note:",  # Notes
    r"^Warning:",  # Warnings
    r"^Important:",  # Important notes
    r"^IMPORTANT:",  # Important notes (caps)
    r"^CRITICAL:",  # Critical notes
    r"^Args?:",  # Arguments
    r"^Parameters?:",  # Parameters
    r"^Returns?:",  # Returns
    r"^Raises?:",  # Raises
]

# Precompiled regex patterns for performance (compiled once at module load)
_COMPILED_REDUNDANT = [(re.compile(p, re.IGNORECASE), r) for p, r in REDUNDANT_PHRASES]
_COMPILED_WHITESPACE = [(re.compile(p), r) for p, r in WHITESPACE_PATTERNS]
_COMPILED_CODE = [(re.compile(p, re.DOTALL), r) for p, r in CODE_COMPRESSION_PATTERNS]


def compress_tool_description(description: str, target_length: int) -> str:
    """
    Intelligently compress a tool description while preserving meaning.
    
    This function applies multiple compression strategies:
    1. Remove redundant phrases and filler words
    2. Compress whitespace and formatting
    3. Shorten code examples
    4. Remove duplicate information
    5. Preserve critical structure (headers, lists, warnings)
    
    Args:
        description: Original tool description
        target_length: Target maximum length in characters
        
    Returns:
        Compressed description that fits within target_length
    """
    if len(description) <= target_length:
        return description
    
    original_length = len(description)
    compressed = description
    
    # #region agent log
    def _log_tool_debug(location: str, message: str, data: dict, hypothesis_id: str = "C"):
        import time
        import json
        log_entry = {
            "sessionId": "3522b1",
            "id": f"log_{int(time.time()*1000)}_{hypothesis_id}",
            "timestamp": int(time.time() * 1000),
            "location": location,
            "message": message,
            "data": data,
            "hypothesisId": hypothesis_id
        }
        try:
            with open("/var/.cursor/debug-3522b1.log", "a") as f:
                f.write(json.dumps(log_entry) + "\n")
        except Exception:
            pass
    
    _log_tool_debug(
        "tool_compressor.py:compress_tool_description:start",
        "Starting tool description compression",
        {
            "original_length": original_length,
            "target_length": target_length,
            "description_preview": description[:200]
        }
    )
    # #endregion
    
    # Stage 1: Remove redundant phrases
    logger.debug(f"Stage 1: Removing redundant phrases (current: {len(compressed)} chars)")
    compressed = _remove_redundant_phrases(compressed)
    logger.debug(f"After stage 1: {len(compressed)} chars")
    
    # Stage 2: Compress whitespace
    logger.debug(f"Stage 2: Compressing whitespace")
    compressed = _compress_whitespace(compressed)
    logger.debug(f"After stage 2: {len(compressed)} chars")
    
    # Stage 3: Compress code examples
    logger.debug(f"Stage 3: Compressing code examples")
    compressed = _compress_code_examples(compressed)
    logger.debug(f"After stage 3: {len(compressed)} chars")
    
    # Stage 4: Remove duplicate sentences
    logger.debug(f"Stage 4: Removing duplicate sentences")
    compressed = _remove_duplicate_sentences(compressed)
    logger.debug(f"After stage 4: {len(compressed)} chars")
    
    # Stage 5: Shorten verbose sections if still too long
    if len(compressed) > target_length:
        logger.debug(f"Stage 5: Shortening verbose sections (target: {target_length})")
        compressed = _shorten_verbose_sections(compressed, target_length)
        logger.debug(f"After stage 5: {len(compressed)} chars")
    
    # Stage 6: Smart truncation as last resort (preserve structure)
    if len(compressed) > target_length:
        logger.debug(f"Stage 6: Smart truncation (target: {target_length})")
        compressed = _smart_truncate(compressed, target_length)
        logger.debug(f"After stage 6: {len(compressed)} chars")
    
    compression_ratio = (1 - len(compressed) / original_length) * 100
    logger.debug(
        f"Compressed description: {original_length} -> {len(compressed)} chars "
        f"({compression_ratio:.1f}% reduction)"
    )
    
    # #region agent log
    _log_tool_debug(
        "tool_compressor.py:compress_tool_description:complete",
        "Tool description compression completed",
        {
            "original_length": original_length,
            "compressed_length": len(compressed),
            "target_length": target_length,
            "compression_ratio": round(compression_ratio, 1),
            "within_target": len(compressed) <= target_length,
            "compressed_preview": compressed[:300]
        }
    )
    # #endregion
    
    return compressed


def _remove_redundant_phrases(text: str) -> str:
    """Remove redundant phrases while preserving meaning."""
    result = text
    for pattern, replacement in _COMPILED_REDUNDANT:
        result = pattern.sub(replacement, result)
    return result


def _compress_whitespace(text: str) -> str:
    """Compress excessive whitespace and formatting."""
    result = text
    for pattern, replacement in _COMPILED_WHITESPACE:
        result = pattern.sub(replacement, result)
    return result


def _compress_code_examples(text: str) -> str:
    """Compress code examples while keeping them functional."""
    result = text
    
    # Apply code compression patterns
    for pattern, replacement in _COMPILED_CODE:
        result = pattern.sub(replacement, result)
    
    # Compress multi-line code blocks by removing empty lines
    def compress_code_block(match):
        code = match.group(1)
        lang = match.group(0).split('\n')[0]
        # Remove empty lines and excessive comments
        lines = code.split('\n')
        compressed_lines = []
        for line in lines:
            stripped = line.strip()
            # Keep non-empty lines and important comments
            if stripped:
                # Check if it's a short comment that should be removed
                is_short_comment = stripped.startswith('#') and len(stripped) < 20
                if is_short_comment:
                    # Preserve important short comments
                    comment_lower = stripped.lower()
                    if any(kw in comment_lower for kw in IMPORTANT_SHORT_COMMENTS):
                        compressed_lines.append(line)
                else:
                    compressed_lines.append(line)
        return lang + '\n' + '\n'.join(compressed_lines) + '\n```'
    
    result = re.sub(r'```\w*\n(.*?)```', compress_code_block, result, flags=re.DOTALL)
    
    return result


def _remove_duplicate_sentences(text: str) -> str:
    """Remove duplicate or near-duplicate sentences while preserving structure."""
    # Split by sentence-ending punctuation but keep the separators
    parts = re.split(r'((?<=[.!?])\s+)', text)
    
    seen = set()
    result = []
    
    i = 0
    while i < len(parts):
        sentence = parts[i]
        separator = parts[i + 1] if i + 1 < len(parts) else ""
        
        # Normalize for comparison (lowercase, remove extra spaces)
        normalized = ' '.join(sentence.lower().split())
        
        # Skip if we've seen a very similar sentence
        if normalized not in seen and len(normalized) > 10:
            seen.add(normalized)
            result.append(sentence)
            if separator:
                result.append(separator)
        elif len(normalized) <= 10:
            # Keep short sentences (might be important)
            result.append(sentence)
            if separator:
                result.append(separator)
        
        i += 2 if separator else 1
    
    return ''.join(result)


def _shorten_verbose_sections(text: str, target_length: int) -> str:
    """Shorten verbose sections while preserving important ones."""
    # Split by double newlines (paragraphs/sections)
    sections = re.split(r'\n\n+', text)
    
    if len(sections) <= 1:
        return text
    
    # Score sections by importance
    scored_sections = []
    for i, section in enumerate(sections):
        score = _score_section_importance(section)
        # Boost first few sections (usually most important)
        if i < 3:
            score += 20 - (i * 5)
        scored_sections.append((score, i, section))
    
    # Sort by importance (highest first)
    scored_sections.sort(key=lambda x: x[0], reverse=True)
    
    # Build result, adding sections until we hit target
    result_sections = []
    current_length = 0
    
    for score, original_idx, section in scored_sections:
        section_length = len(section) + 2  # +2 for \n\n
        if current_length + section_length <= target_length:
            result_sections.append((original_idx, section))
            current_length += section_length
        elif current_length < target_length * 0.9:
            # Try to fit a shortened version of important sections
            remaining = target_length - current_length - 50
            if remaining > 200 and score > 60:
                # Shorten this section to fit
                shortened = section[:remaining] + "..."
                result_sections.append((original_idx, shortened))
                current_length += len(shortened) + 2
    
    # Sort back to original order
    result_sections.sort(key=lambda x: x[0])
    
    return '\n\n'.join(section for _, section in result_sections)


def _score_section_importance(section: str) -> int:
    """Score a section's importance (higher = more important)."""
    score = 50  # Base score
    
    # Check for important markers
    section_lower = section.lower()
    section_start = section[:100].lower() if len(section) > 100 else section_lower
    
    # Critical importance - never remove
    if any(marker in section_lower for marker in ['critical', 'never', 'must not', 'do not', 'important:']):
        score += 50
    
    # High importance markers
    if any(marker in section_lower for marker in ['important', 'warning', 'error', 'required']):
        score += 30
    
    # XML-style tags are structural - keep them
    if re.match(r'^<[a-z-]+>', section) or re.search(r'</[a-z-]+>$', section):
        score += 40
    
    # Medium importance markers
    if any(marker in section_start for marker in ['note:', 'example', 'usage', 'parameter', 'argument']):
        score += 20
    
    # Structure markers (headers, lists)
    if re.match(r'^#+\s+', section):
        score += 15
    
    # Numbered lists are usually step-by-step instructions - important
    if re.match(r'^\d+\.\s+', section):
        score += 25
    
    # Bullet lists
    if re.match(r'^-\s+', section):
        score += 10
    
    # Code blocks are important
    if '```' in section:
        score += 25
    
    # First section is usually the main description - very important
    # (This is handled by keeping original order)
    
    # Penalize very long sections (likely verbose) but not too much
    if len(section) > 2000:
        score -= 5
    elif len(section) > 1000:
        score -= 2
    
    # Penalize sections that look like filler
    filler_words = ['basically', 'essentially', 'simply', 'just', 'really']
    filler_count = sum(1 for word in filler_words if word in section_lower)
    score -= filler_count * 3
    
    # Boost sections with specific technical content
    if any(marker in section_lower for marker in ['git ', 'npm ', 'command', 'terminal', 'shell']):
        score += 10
    
    return score


def _smart_truncate(text: str, target_length: int) -> str:
    """
    Smart truncation that preserves structure.
    
    Instead of cutting at arbitrary point, tries to:
    1. Keep complete sentences
    2. Preserve section headers
    3. Keep the beginning (usually most important)
    4. Add truncation notice
    """
    if len(text) <= target_length:
        return text
    
    # Reserve space for truncation notice
    notice = "\n\n[... truncated for length]"
    effective_target = target_length - len(notice)
    
    # Try to find a good break point
    # Look for sentence end near target
    break_points = []
    for match in re.finditer(r'[.!?]\s+', text[:effective_target + 200]):
        if match.end() <= effective_target:
            break_points.append(match.end())
    
    if break_points:
        # Use the last good break point
        cut_point = break_points[-1]
    else:
        # Fall back to paragraph break
        para_breaks = [m.end() for m in re.finditer(r'\n\n', text[:effective_target + 100])]
        if para_breaks:
            cut_point = para_breaks[-1]
        else:
            # Last resort: cut at target
            cut_point = effective_target
    
    return text[:cut_point].rstrip() + notice


def estimate_compression_ratio(description: str, target_length: int) -> float:
    """
    Estimate how much compression will be achieved.
    
    Args:
        description: Original description
        target_length: Target length
        
    Returns:
        Estimated compression ratio (0.0 to 1.0, where 1.0 = no compression needed)
    """
    if len(description) <= target_length:
        return 1.0
    
    # Quick estimate based on redundant phrase density
    redundant_chars = 0
    for pattern, replacement in REDUNDANT_PHRASES:
        matches = re.findall(pattern, description, flags=re.IGNORECASE)
        for match in matches:
            redundant_chars += len(match) - len(replacement)
    
    estimated_compressed = len(description) - redundant_chars
    
    if estimated_compressed <= target_length:
        return target_length / len(description)
    else:
        # Will need more aggressive compression
        return target_length / len(description) * 0.9
