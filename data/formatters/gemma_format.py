"""
gemma_format.py — Gemma/Gemma-2 conversation format (fallback for google/gemma-4-* models).

Format:
<start_of_turn>user
{user}<end_of_turn>
<start_of_turn>model
{assistant}<end_of_turn>
"""

from __future__ import annotations

from typing import List, Optional


class GemmaFormatter:
    """Formats conversations in Gemma chat format.

    Args:
        system_prompt: System prompt text. Gemma doesn't have a native system
            token, so it is prepended to the first user message.
    """

    START_TURN = "<start_of_turn>"
    END_TURN = "<end_of_turn>"
    BOS = "<bos>"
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
        """Format a single-turn conversation in Gemma format.

        Gemma prepends the system prompt to the first user turn since there
        is no dedicated system role token.

        Args:
            user: User message text.
            assistant: Assistant response text.
            system: System prompt (overrides default if provided).

        Returns:
            Fully formatted Gemma string.

        Raises:
            ValueError: If user or assistant text is empty.
        """
        if not user or not user.strip():
            raise ValueError("User message cannot be empty.")
        if not assistant or not assistant.strip():
            raise ValueError("Assistant response cannot be empty.")

        sys_text = (system or self.system_prompt).strip()
        user_with_system = f"{sys_text}\n\n{user.strip()}"

        return (
            f"{self.BOS}"
            f"{self.START_TURN}user\n{user_with_system}{self.END_TURN}\n"
            f"{self.START_TURN}model\n{assistant.strip()}{self.END_TURN}"
        )

    def format_multi_turn(
        self,
        messages: List[dict],
        system: Optional[str] = None,
    ) -> str:
        """Format a multi-turn Gemma conversation.

        Args:
            messages: List of dicts with 'role' ('user'/'assistant') and 'content'.
            system: System prompt (prepended to first user turn).

        Returns:
            Multi-turn Gemma format string.
        """
        sys_text = (system or self.system_prompt).strip()
        parts = [self.BOS]
        first_user_seen = False

        for msg in messages:
            role = msg.get("role", "").strip()
            content = msg.get("content", "").strip()

            if role == "user":
                if not first_user_seen:
                    content = f"{sys_text}\n\n{content}"
                    first_user_seen = True
                parts.append(f"{self.START_TURN}user\n{content}{self.END_TURN}")
            elif role == "assistant":
                parts.append(f"{self.START_TURN}model\n{content}{self.END_TURN}")
            else:
                raise ValueError(f"Unknown role '{role}'. Expected 'user' or 'assistant'.")

        return "\n".join(parts)

    def extract_response(self, text: str) -> str:
        """Extract the model response from a Gemma-formatted string.

        Args:
            text: Full Gemma format string.

        Returns:
            Model response text with special tokens stripped.
        """
        marker = f"{self.START_TURN}model\n"
        idx = text.rfind(marker)
        if idx == -1:
            return text
        response = text[idx + len(marker):]
        if self.END_TURN in response:
            response = response[: response.index(self.END_TURN)]
        return response.strip()

    def get_prompt_only(self, user: str, system: Optional[str] = None) -> str:
        """Return the prompt portion (no assistant response) for inference.

        Args:
            user: User message.
            system: Optional system prompt override.

        Returns:
            Gemma prompt string ending just before model response.
        """
        sys_text = (system or self.system_prompt).strip()
        user_with_system = f"{sys_text}\n\n{user.strip()}"
        return (
            f"{self.BOS}"
            f"{self.START_TURN}user\n{user_with_system}{self.END_TURN}\n"
            f"{self.START_TURN}model\n"
        )
