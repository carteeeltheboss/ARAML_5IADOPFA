# ==============================================================================
# Style Adapter & Dynamic Personalization (Persona, Profile, Few-Shot Exemplars)
# ==============================================================================

from __future__ import annotations

import logging
from typing import Literal

from pydantic import BaseModel, Field

from memory.episodes import Episode

logger = logging.getLogger(__name__)

DEFAULT_IMMUTABLE_PERSONA = (
    "You are the autonomous AI digital twin of Karim HANFAOUI (@carteeeltheboss), "
    "a final-year Artificial Intelligence engineering student at EMSI (5IADO-G2, 2026-2027) "
    "working under the academic supervision of Mme. Kaoutar Karboub.\n"
    "Target environment: Local server with an NVIDIA RTX 4070 GPU (8 GB VRAM), executing locally "
    "with strict privacy guarantees and offline vector memory."
)


class StyleProfile(BaseModel):
    """Configuration governing response tone, density, and formatting."""
    conciseness: Literal["high", "medium", "detailed"] = "high"
    tone: Literal["technical", "academic", "direct"] = "technical"
    include_code_examples: bool = True
    language_preference: Literal["auto", "fr", "en"] = "auto"
    custom_instructions: str = ""


class StyleAdapter:
    """Injects persona, behavioral guidelines, and few-shot exemplars into agent prompts."""

    def __init__(
        self,
        immutable_persona: str = DEFAULT_IMMUTABLE_PERSONA,
        default_profile: StyleProfile | None = None,
    ) -> None:
        self.immutable_persona = immutable_persona
        self.profile = default_profile or StyleProfile()

    def build_system_prompt(
        self,
        base_instructions: str = "",
        profile_override: StyleProfile | None = None,
        exemplars: list[Episode] | None = None,
    ) -> str:
        """Compose complete system prompt incorporating identity, style rules, and past exemplars."""
        active_profile = profile_override or self.profile
        sections: list[str] = []

        # 1. Immutable Persona
        sections.append("### IMMUTABLE DIGITAL TWIN IDENTITY")
        sections.append(self.immutable_persona)

        # 2. Dynamic Style Guidelines
        sections.append("\n### STYLE & COMMUNICATION DIRECTIVES")
        style_rules = [
            f"- **Conciseness**: {active_profile.conciseness.upper()} (get straight to the point, omit conversational filler).",
            f"- **Tone**: {active_profile.tone.upper()} (authoritative, precise, engineering-grounded).",
            f"- **Language**: Match user language (French or English); if technical term is standard in EN, preserve it.",
        ]
        if active_profile.include_code_examples:
            style_rules.append("- **Code**: Provide minimal, runnable snippets with strict typing.")
        if active_profile.custom_instructions:
            style_rules.append(f"- **Specific Preference**: {active_profile.custom_instructions}")

        sections.append("\n".join(style_rules))

        # 3. Base Task Instructions
        if base_instructions.strip():
            sections.append("\n### OPERATING PROTOCOL")
            sections.append(base_instructions.strip())

        # 4. Few-Shot Demonstration Exemplars from Episodic Memory
        if exemplars and len(exemplars) > 0:
            sections.append("\n### GROUNDED EXEMPLARS (LEARNED USER PREFERENCES)")
            for i, ex in enumerate(exemplars, 1):
                clean_query = ex.query.strip().replace("\n", " ")
                clean_resp = ex.response.strip()
                sections.append(
                    f"Example {i}:\n"
                    f"User: {clean_query}\n"
                    f"Assistant: {clean_resp}\n"
                )

        return "\n\n".join(sections)

    def infer_profile_from_preferences(self, preference_pairs: list[Any]) -> StyleProfile:
        """Analyze preference pairs (chosen vs rejected) to adapt style parameters."""
        if not preference_pairs:
            return self.profile

        total_pairs = len(preference_pairs)
        shorter_chosen_count = 0
        code_in_chosen_count = 0

        for p in preference_pairs:
            chosen = getattr(p, "chosen", "")
            rejected = getattr(p, "rejected", "")
            if len(chosen) < len(rejected):
                shorter_chosen_count += 1
            if "```" in chosen:
                code_in_chosen_count += 1

        # If user consistently prefers shorter answers in >= 60% of edits
        new_conciseness: Literal["high", "medium", "detailed"] = "high"
        if shorter_chosen_count / total_pairs >= 0.6:
            new_conciseness = "high"
        elif shorter_chosen_count / total_pairs <= 0.3:
            new_conciseness = "detailed"
        else:
            new_conciseness = "medium"

        new_profile = StyleProfile(
            conciseness=new_conciseness,
            tone="technical",
            include_code_examples=(code_in_chosen_count / total_pairs) >= 0.4,
            language_preference="auto",
        )
        self.profile = new_profile
        logger.info("Updated StyleProfile from %d preference pairs: conciseness=%s", total_pairs, new_conciseness)
        return new_profile
