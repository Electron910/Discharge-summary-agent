import json
import os
import re
from typing import Optional
from src.llm_client import LLMClient


DIFF_ANALYSIS_PROMPT = """You are analyzing the differences between an agent's discharge summary draft and a doctor's edited version.

Identify the specific corrections the doctor made. Categorize each correction.

ORIGINAL DRAFT:
---
{original}
---

DOCTOR'S EDITED VERSION:
---
{edited}
---

Respond with ONLY a JSON object:
{{
    "corrections": [
        {{
            "category": "<TERMINOLOGY | COMPLETENESS | FORMATTING | PRECISION | OTHER>",
            "original_text": "<what the agent wrote>",
            "corrected_text": "<what the doctor changed it to>",
            "section": "<which section this was in>",
            "pattern": "<generalizable rule, e.g. 'Use clinical terminology in diagnosis fields'>"
        }}
    ],
    "summary": "<brief summary of edit patterns>"
}}"""


CORRECTION_MEMORY_SYNTHESIS_PROMPT = """You are building a correction memory from accumulated doctor edit patterns.

Given the following edit patterns collected across multiple patient drafts, synthesize a concise set of learned preferences that can be injected into future prompts to reduce edit burden.

ACCUMULATED PATTERNS:
{patterns}

Rules:
- Only include patterns that appear consistently (in 2+ drafts)
- Each preference should be actionable and specific
- Do NOT include preferences that would cause the agent to fabricate data
- Focus on phrasing, formatting, terminology, and standard completeness items
- Keep each preference to one sentence

Respond with ONLY a JSON object:
{{
    "learned_preferences": [
        {{
            "preference": "<specific, actionable instruction>",
            "category": "<TERMINOLOGY | COMPLETENESS | FORMATTING | PRECISION>",
            "frequency": <how many drafts this pattern appeared in>,
            "confidence": <0.0 to 1.0>
        }}
    ],
    "correction_memory_text": "<formatted text block suitable for injection into extraction prompts>"
}}"""


class CorrectionMemoryBuilder:
    def __init__(self, llm_client: Optional[LLMClient] = None):
        self.llm = llm_client or LLMClient()
        self.all_corrections: list[dict] = []
        self.learned_preferences: list[dict] = []
        self.correction_memory_text: str = ""
        self.rounds: list[dict] = []

    def analyze_edit_pair(self, original_path: str, edited_path: str) -> list[dict]:
        with open(original_path, "r", encoding="utf-8") as f:
            original = f.read()
        with open(edited_path, "r", encoding="utf-8") as f:
            edited = f.read()

        prompt = DIFF_ANALYSIS_PROMPT.format(original=original, edited=edited)

        try:
            response = self.llm.call(
                "You are analyzing clinical document edit patterns.",
                prompt,
                json_mode=True,
            )
            response = response.strip()
            if "```json" in response:
                start = response.index("```json") + 7
                end = response.index("```", start)
                response = response[start:end].strip()
            elif "```" in response:
                start = response.index("```") + 3
                end = response.index("```", start)
                response = response[start:end].strip()

            data = json.loads(response)
            corrections = data.get("corrections", [])
            self.all_corrections.extend(corrections)
            return corrections
        except Exception as e:
            print(f"Edit analysis failed: {e}")
            return []

    def analyze_batch(self, pairs: list[tuple[str, str]]) -> list[dict]:
        all_corrections = []
        for original_path, edited_path in pairs:
            corrections = self.analyze_edit_pair(original_path, edited_path)
            all_corrections.extend(corrections)
            print(f"Analyzed: {os.path.basename(original_path)} → {len(corrections)} corrections")
        return all_corrections

    def synthesize_memory(self) -> str:
        if not self.all_corrections:
            self.correction_memory_text = ""
            return ""

        patterns_text = json.dumps(self.all_corrections, indent=2)

        prompt = CORRECTION_MEMORY_SYNTHESIS_PROMPT.format(patterns=patterns_text)

        try:
            response = self.llm.call(
                "You are building a correction memory for a clinical AI agent.",
                prompt,
                json_mode=True,
            )
            response = response.strip()
            if "```json" in response:
                start = response.index("```json") + 7
                end = response.index("```", start)
                response = response[start:end].strip()
            elif "```" in response:
                start = response.index("```") + 3
                end = response.index("```", start)
                response = response[start:end].strip()

            data = json.loads(response)
            self.learned_preferences = data.get("learned_preferences", [])
            self.correction_memory_text = data.get("correction_memory_text", "")
            return self.correction_memory_text
        except Exception as e:
            print(f"Memory synthesis failed: {e}")
            self.correction_memory_text = self._fallback_synthesis()
            return self.correction_memory_text

    def _fallback_synthesis(self) -> str:
        category_patterns = {}
        for c in self.all_corrections:
            cat = c.get("category", "OTHER")
            pattern = c.get("pattern", "")
            if pattern:
                if cat not in category_patterns:
                    category_patterns[cat] = []
                category_patterns[cat].append(pattern)

        lines = ["Learned preferences from prior clinician feedback:"]
        for cat, patterns in category_patterns.items():
            lines.append(f"\n{cat}:")
            seen = set()
            for p in patterns:
                if p not in seen:
                    lines.append(f"  - {p}")
                    seen.add(p)
        return "\n".join(lines)

    def save_memory(self, output_path: str):
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        data = {
            "correction_memory_text": self.correction_memory_text,
            "learned_preferences": self.learned_preferences,
            "total_corrections_analyzed": len(self.all_corrections),
            "all_corrections": self.all_corrections,
            "rounds": self.rounds,
        }
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def load_memory(self, input_path: str):
        if not os.path.isfile(input_path):
            return
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.correction_memory_text = data.get("correction_memory_text", "")
        self.learned_preferences = data.get("learned_preferences", [])
        self.all_corrections = data.get("all_corrections", [])
        self.rounds = data.get("rounds", [])

    def record_round(self, round_num: int, metrics: dict):
        self.rounds.append({
            "round": round_num,
            "metrics": metrics,
            "preferences_count": len(self.learned_preferences),
            "corrections_analyzed": len(self.all_corrections),
        })
