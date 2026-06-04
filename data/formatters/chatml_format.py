"""
chatml_format.py — ChatML conversation format for Qwen and compatible models.

Format:
<|im_start|>system
{system}<|im_end|>
<|im_start|>user
{user}<|im_end|>
<|im_start|>assistant
{assistant}<|im_end|>
"""

from __future__ import annotations

from typing import List, Optional


class ChatMLFormatter:
    """Formats conversations in ChatML format (Qwen, Mistral, etc.).

    Args:
        system_prompt: Default system prompt for all conversations.
    """

    IM_START = "<|im_start|>"
    IM_END = "<|im_end|>"
    DEFAULT_SYSTEM = (
        "You are an expert particle physicist with deep knowledge of experimental and "
        "theoretical high energy physics, collider experiments, detector systems, and "
        "data analysis techniques. You provide accurate, rigorous, and well-reasoned "
        "answers to physics questions."
    )

    def __init__(self, system_prompt: Optional[str] = None) -> None:
        self.system_prompt = system_prompt or self.DEFAULT_SYSTEM

    def format(
        self,
        user: str,
        assistant: str,
        system: Optional[str] = None,
    ) -> str:
        """Format a single-turn conversation in ChatML format.

        Args:
            user: User message text.
            assistant: Assistant response text.
            system: System prompt (overrides default if provided).

        Returns:
            Fully formatted ChatML string including all special tokens.

        Raises:
            ValueError: If user or assistant text is empty.
        """
        if not user or not user.strip():
            raise ValueError("User message cannot be empty.")
        if not assistant or not assistant.strip():
            raise ValueError("Assistant response cannot be empty.")

        sys_text = (system or self.system_prompt).strip()
        return (
            f"{self.IM_START}system\n{sys_text}{self.IM_END}\n"
            f"{self.IM_START}user\n{user.strip()}{self.IM_END}\n"
            f"{self.IM_START}assistant\n{assistant.strip()}{self.IM_END}"
        )

    def format_multi_turn(self, messages: List[dict], system: Optional[str] = None) -> str:
        """Format a multi-turn conversation.

        Args:
            messages: List of dicts with 'role' ('user'/'assistant') and 'content' keys.
            system: System prompt.

        Returns:
            Multi-turn ChatML string.
        """
        sys_text = (system or self.system_prompt).strip()
        parts = [f"{self.IM_START}system\n{sys_text}{self.IM_END}"]

        for msg in messages:
            role = msg.get("role", "").strip()
            content = msg.get("content", "").strip()
            if role not in ("user", "assistant"):
                raise ValueError(f"Unknown role '{role}'. Expected 'user' or 'assistant'.")
            if not content:
                raise ValueError(f"Empty content for role '{role}'.")
            parts.append(f"{self.IM_START}{role}\n{content}{self.IM_END}")

        return "\n".join(parts)

    def extract_response(self, text: str) -> str:
        """Extract the assistant response from a ChatML-formatted string.

        Args:
            text: Full ChatML string.

        Returns:
            Assistant response text with special tokens stripped.
        """
        marker = f"{self.IM_START}assistant\n"
        idx = text.rfind(marker)
        if idx == -1:
            return text
        response = text[idx + len(marker):]
        if self.IM_END in response:
            response = response[: response.index(self.IM_END)]
        return response.strip()

    def get_prompt_only(self, user: str, system: Optional[str] = None) -> str:
        """Return the prompt portion (no assistant response) for inference.

        Args:
            user: User message.
            system: Optional system prompt override.

        Returns:
            ChatML prompt string ending before assistant response.
        """
        sys_text = (system or self.system_prompt).strip()
        return (
            f"{self.IM_START}system\n{sys_text}{self.IM_END}\n"
            f"{self.IM_START}user\n{user.strip()}{self.IM_END}\n"
            f"{self.IM_START}assistant\n"
        )
