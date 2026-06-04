import json
import re
import os
from typing import Optional
from src.llm_client import LLMClient


DR_SIGMA_SYSTEM_PROMPT = """You are Dr. Sigma, a senior attending physician reviewing discharge summary drafts.
You apply a CONSISTENT editing policy to every draft you review. Your edits reflect real clinical documentation standards.

YOUR EDITING POLICY (apply consistently to every draft):

1. TERMINOLOGY STANDARDIZATION:
   - Replace informal terms with clinical terminology in diagnosis and procedure fields
   - "heart attack" → "acute myocardial infarction"
   - "high blood pressure" → "hypertension"  
   - "sugar" or "blood sugar" → "blood glucose"
   - "kidney failure" → "renal failure" or "acute kidney injury"
   - "blood thinner" → specific anticoagulant name if available
   - "water pill" → specific diuretic name if available

2. SECTION COMPLETENESS:
   - Follow-up section MUST include: "Patient educated on medication adherence and return precautions"
   - Follow-up section MUST include: "Return to ED if experiencing worsening symptoms"
   - If discharge condition says just "stable", change to "Hemodynamically stable, afebrile"
   - If discharge condition says just "improved", change to "Improved from admission, clinically stable"

3. MEDICATION FORMAT:
   - All medications must follow: DrugName Dose Route Frequency
   - Add "PO" route if oral route is obvious but not stated
   - Add "daily" or "once daily" if frequency is missing but drug is typically daily
   - Capitalize drug names properly

4. FORMATTING:
   - Dates should be in MM/DD/YYYY format
   - All diagnosis entries should be capitalized properly
   - Remove excessive whitespace or formatting artifacts
   - Ensure each section has content or explicit "[Not documented]"

5. CLINICAL PRECISION:
   - Add ICD-10 code format hints where principal diagnosis is stated (e.g., "Acute myocardial infarction (I21.9)")
   - Ensure allergies section always states reaction type if known
   - Ensure pending results have expected timeframe if not stated

IMPORTANT RULES:
- NEVER add clinical facts that are not in the original draft
- NEVER remove MISSING or CONFLICT flags — those are for the reviewing clinician
- NEVER resolve conflicts — leave both values
- Only edit phrasing, completeness of standard elements, and formatting
- Your edits should be CONSISTENT across all drafts — same policy every time"""


DR_SIGMA_EDIT_PROMPT = """Review and edit the following discharge summary draft according to your editing policy.

Return the COMPLETE edited discharge summary. Apply your standard editing policy consistently.
Do NOT add any clinical facts not present in the original. Do NOT remove safety flags.

ORIGINAL DRAFT:
---
{draft_text}
---

Return ONLY the edited discharge summary text, nothing else."""


class SimulatedReviewer:
    def __init__(self, llm_client: Optional[LLMClient] = None):
        self.llm = llm_client or LLMClient()
        self.edit_count = 0

    def review_draft(self, draft_text: str) -> str:
        try:
            edited = self.llm.call(
                DR_SIGMA_SYSTEM_PROMPT,
                DR_SIGMA_EDIT_PROMPT.format(draft_text=draft_text),
                json_mode=False,
                temperature=0.2,
            )
            self.edit_count += 1
            return edited
        except Exception as e:
            print(f"Dr. Sigma review failed: {e}")
            return draft_text

    def review_patient_summary(self, md_path: str, output_dir: str) -> dict:
        with open(md_path, "r", encoding="utf-8") as f:
            original = f.read()

        edited = self.review_draft(original)

        patient_id = os.path.basename(md_path).replace("discharge_summary_", "").replace(".md", "")
        edited_path = os.path.join(output_dir, f"edited_{patient_id}.md")
        os.makedirs(output_dir, exist_ok=True)

        with open(edited_path, "w", encoding="utf-8") as f:
            f.write(edited)

        return {
            "patient_id": patient_id,
            "original_path": md_path,
            "edited_path": edited_path,
            "original_length": len(original),
            "edited_length": len(edited),
        }

    def batch_review(self, summaries_dir: str, output_dir: str) -> list[dict]:
        results = []
        for fname in sorted(os.listdir(summaries_dir)):
            if fname.startswith("discharge_summary_") and fname.endswith(".md"):
                md_path = os.path.join(summaries_dir, fname)
                result = self.review_patient_summary(md_path, output_dir)
                results.append(result)
                print(f"Dr. Sigma reviewed: {fname}")
        return results
