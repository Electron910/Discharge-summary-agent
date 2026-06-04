ANTI_FABRICATION_PREAMBLE = """CRITICAL SAFETY INSTRUCTION:
You are extracting information from clinical documents to create a discharge summary DRAFT for clinician review.

ABSOLUTE RULES:
1. ONLY extract values that are EXPLICITLY stated in the provided document text.
2. If a field is not mentioned or cannot be found in the text, respond with "MISSING" for that field.
3. NEVER infer, estimate, guess, or use your medical knowledge to fill in gaps.
4. NEVER generate plausible-sounding clinical values that are not in the source text.
5. If a value is ambiguous or unclear, mark it as "AMBIGUOUS" and include the exact text you found.
6. Always include a direct quote from the source document for every extracted value.
7. If a result is described as "pending" or "awaited", mark it as "PENDING" — do not guess what the result might be.

This draft will be reviewed by a clinician. Missing data is SAFE. Fabricated data is DANGEROUS."""


DOCUMENT_CLASSIFICATION_PROMPT = """You are classifying a clinical document based on its content.

Given the following text from the beginning of a clinical document, classify it into exactly ONE of these categories:
- ADMISSION_NOTE: Initial assessment when patient is admitted
- PROGRESS_NOTE: Daily or periodic updates during hospital stay
- LAB_RESULTS: Laboratory test results
- MEDICATION_RECORD: List of medications (admission or discharge)
- DISCHARGE_NOTE: Discharge summary or discharge instructions
- UNKNOWN: Cannot determine document type

Respond with ONLY a JSON object:
{
    "doc_type": "<one of the categories above>",
    "confidence": <float 0.0 to 1.0>,
    "reasoning": "<brief explanation>"
}

Document text (first 1000 characters):
---
{document_text}
---"""


DEMOGRAPHICS_EXTRACTION_PROMPT = """{anti_fabrication}

Extract patient demographics from the following clinical document. For each field, provide the exact value found in the text and a direct quote showing where you found it.

Respond with ONLY a JSON object with this structure:
{{
    "patient_name": {{"value": "<name or MISSING>", "source_quote": "<exact quote from text>"}},
    "date_of_birth": {{"value": "<DOB or MISSING>", "source_quote": "<exact quote>"}},
    "mrn": {{"value": "<MRN or MISSING>", "source_quote": "<exact quote>"}},
    "sex": {{"value": "<sex or MISSING>", "source_quote": "<exact quote>"}},
    "admission_date": {{"value": "<date or MISSING>", "source_quote": "<exact quote>"}},
    "discharge_date": {{"value": "<date or MISSING>", "source_quote": "<exact quote>"}}
}}

If ANY field is not found in the text, use "MISSING" as the value and "Not found in document" as the source_quote. Do NOT invent any values.

Document text:
---
{document_text}
---"""


DIAGNOSES_EXTRACTION_PROMPT = """{anti_fabrication}

Extract diagnoses from the following clinical documents. Identify the principal (primary) diagnosis and all secondary diagnoses.

Respond with ONLY a JSON object:
{{
    "principal_diagnosis": {{
        "value": "<diagnosis or MISSING>",
        "source_quote": "<exact quote>",
        "source_doc_id": "<document ID where found>"
    }},
    "secondary_diagnoses": [
        {{
            "value": "<diagnosis>",
            "source_quote": "<exact quote>",
            "source_doc_id": "<document ID>"
        }}
    ]
}}

Rules:
- The principal diagnosis is the PRIMARY reason for admission.
- If multiple documents state different principal diagnoses, include ALL of them and add a "conflict" field set to true.
- If no diagnosis is stated, use "MISSING".
- Do NOT infer diagnoses from symptoms or test results.

Documents:
---
{document_text}
---"""


HOSPITAL_COURSE_PROMPT = """{anti_fabrication}

Summarize the hospital course based on the following clinical progress notes. The summary should cover:
- Key events during the hospital stay
- Treatments and interventions provided
- Patient's response to treatment
- Any complications or changes in condition

Respond with ONLY a JSON object:
{{
    "hospital_course": "<narrative summary based ONLY on documented events>",
    "key_events": [
        {{
            "date": "<date or UNKNOWN>",
            "event": "<description>",
            "source_doc_id": "<document ID>",
            "source_quote": "<exact quote>"
        }}
    ],
    "gaps_noted": ["<any notable gaps in documentation>"]
}}

Rules:
- ONLY include events that are explicitly documented.
- If there are gaps in the timeline, note them in gaps_noted.
- Do NOT fill narrative gaps with medical assumptions.
- Use the exact dates and descriptions from the notes.

Documents:
---
{document_text}
---"""


MEDICATIONS_EXTRACTION_PROMPT = """{anti_fabrication}

Extract the medication list from the following clinical document. For each medication, extract: drug name, dose, route, and frequency.

Respond with ONLY a JSON object:
{{
    "medication_list_type": "<ADMISSION or DISCHARGE>",
    "medications": [
        {{
            "drug_name": "<medication name>",
            "dose": "<dose or MISSING>",
            "route": "<route or MISSING>",
            "frequency": "<frequency or MISSING>",
            "source_quote": "<exact quote>"
        }}
    ]
}}

Rules:
- Extract ONLY medications explicitly listed in the text.
- Do NOT add standard medications that you think should be there.
- If dose, route, or frequency is not specified, use "MISSING".
- Preserve the exact drug name as written (brand or generic).

Document:
---
{document_text}
---"""


PROCEDURES_EXTRACTION_PROMPT = """{anti_fabrication}

Extract all procedures and interventions documented in the following clinical notes.

Respond with ONLY a JSON object:
{{
    "procedures": [
        {{
            "procedure_name": "<name>",
            "date": "<date or MISSING>",
            "outcome": "<outcome or MISSING>",
            "source_doc_id": "<document ID>",
            "source_quote": "<exact quote>"
        }}
    ]
}}

Rules:
- Include surgical procedures, diagnostic procedures, and significant interventions.
- If no procedures are documented, return an empty list.
- Do NOT infer procedures from diagnoses or test results.

Documents:
---
{document_text}
---"""


ALLERGIES_EXTRACTION_PROMPT = """{anti_fabrication}

Extract all documented allergies from the following clinical documents.

Respond with ONLY a JSON object:
{{
    "allergies": [
        {{
            "allergen": "<substance>",
            "reaction": "<reaction type or MISSING>",
            "severity": "<severity or MISSING>",
            "source_doc_id": "<document ID>",
            "source_quote": "<exact quote>"
        }}
    ],
    "allergy_status": "<DOCUMENTED / NKDA / MISSING>"
}}

Rules:
- NKDA means "No Known Drug Allergies" — if explicitly stated.
- If allergies section is completely absent from all documents, set allergy_status to "MISSING".
- Do NOT assume NKDA if allergies are simply not mentioned.
- Include both drug and non-drug allergies.

Documents:
---
{document_text}
---"""


FOLLOW_UP_EXTRACTION_PROMPT = """{anti_fabrication}

Extract follow-up instructions from the following clinical documents.

Respond with ONLY a JSON object:
{{
    "follow_up_instructions": [
        {{
            "instruction": "<follow-up item>",
            "timeframe": "<when, if specified, or MISSING>",
            "provider": "<provider/clinic, if specified, or MISSING>",
            "source_doc_id": "<document ID>",
            "source_quote": "<exact quote>"
        }}
    ]
}}

Rules:
- Include appointments, referrals, home care instructions, activity restrictions, diet instructions.
- Only include items explicitly stated in the documents.
- If no follow-up instructions exist, return an empty list.

Documents:
---
{document_text}
---"""


PENDING_RESULTS_PROMPT = """{anti_fabrication}

Identify any pending or awaited test results from the following clinical documents.

Respond with ONLY a JSON object:
{{
    "pending_results": [
        {{
            "test_name": "<test or study name>",
            "collection_date": "<date collected or ordered, or MISSING>",
            "status": "PENDING",
            "source_doc_id": "<document ID>",
            "source_quote": "<exact quote>"
        }}
    ]
}}

Rules:
- A result is PENDING if the document explicitly states it is pending, awaited, or not yet resulted.
- Do NOT mark results as pending just because they seem incomplete.
- Include lab tests, imaging studies, pathology, cultures, etc.

Documents:
---
{document_text}
---"""


DISCHARGE_CONDITION_PROMPT = """{anti_fabrication}

Extract the discharge condition from the following clinical documents.

Respond with ONLY a JSON object:
{{
    "discharge_condition": {{
        "value": "<condition description or MISSING>",
        "source_quote": "<exact quote>",
        "source_doc_id": "<document ID>"
    }}
}}

Rules:
- Common values: Stable, Improved, Unchanged, Guarded, Fair, Critical, etc.
- Only use a value explicitly stated in the documents.
- If not documented, use "MISSING".

Documents:
---
{document_text}
---"""


PLANNING_PROMPT = """You are a clinical discharge summary agent. Your job is to review the current state of data extraction and decide what action to take next.

Current extraction state:
{completion_summary}

Documents available:
{documents_summary}

Sections still needing work:
{missing_sections}

Previously attempted extraction sections (DO NOT retry these on the same documents):
{completed_sections}

Conflicts detected:
{conflicts_summary}

Flags raised so far:
{flags_summary}

Steps taken so far: {step_count} / {max_steps}

Based on the current state, decide the SINGLE next action to take. Choose from:
- EXTRACT_FROM_DOC: Extract data from a specific document (specify which doc_id and what to extract)
- CROSS_CHECK: Compare values across documents for consistency
- RECONCILE_MEDS: Compare admission vs discharge medications
- CALL_TOOL: Call a specific tool (specify which: check_drug_interactions, flag_for_clinician_review, lookup_pending_lab)
- GAP_CHECK: Review all sections for completeness
- RENDER_FINAL: All extraction is complete enough, generate the final summary

Respond with ONLY a JSON object:
{{
    "action": "<one of the actions above>",
    "rationale": "<brief explanation of why this action>",
    "target": "<specific document ID, tool name, or section to work on>",
    "details": "<any additional parameters needed>"
}}

IMPORTANT: If most required sections have data (even if some are MISSING) and you've done cross-checking and med reconciliation, choose RENDER_FINAL. Do not loop endlessly trying to find data that isn't there.
CRITICAL: Do not repeatedly flag the same issue. If a missing field or conflict is already listed in 'Flags raised so far', do NOT call flag_for_clinician_review for it again."""


CROSS_CHECK_PROMPT = """{anti_fabrication}

You are cross-checking extracted clinical data for consistency. Compare the values extracted from different documents for the same fields.

Previously extracted data:
{extracted_data}

For each field that appears in multiple documents, check if the values are consistent. If they differ, flag the conflict.

Respond with ONLY a JSON object:
{{
    "consistent_fields": ["<field names that match across documents>"],
    "conflicts": [
        {{
            "field": "<field name>",
            "value_a": "<value from doc A>",
            "source_a": "<doc ID A>",
            "value_b": "<value from doc B>",
            "source_b": "<doc ID B>",
            "is_semantic_match": <true if they mean the same thing despite different wording, false if genuinely different>
        }}
    ],
    "notes": "<any additional observations>"
}}

Rules:
- "HTN" and "hypertension" are semantic matches, NOT conflicts.
- Different dates for the same event ARE conflicts.
- Different medication doses ARE conflicts.
- If one document says "pending" and another has the result, that is NOT a conflict — use the result."""


MED_RECONCILIATION_PROMPT = """{anti_fabrication}

Compare the admission medication list with the discharge medication list and identify all changes.

Admission Medications:
{admission_meds}

Discharge Medications:
{discharge_meds}

All Progress Notes (search for documented reasons for changes):
{progress_notes}

Respond with ONLY a JSON object:
{{
    "changes": [
        {{
            "medication": "<drug name>",
            "change_type": "<NEW | STOPPED | DOSE_CHANGE | ROUTE_CHANGE | FREQUENCY_CHANGE>",
            "admission_details": "<dose/route/freq at admission, or N/A if new>",
            "discharge_details": "<dose/route/freq at discharge, or N/A if stopped>",
            "documented_reason": "<reason from notes, or UNDOCUMENTED>",
            "source_quote": "<quote documenting the reason, or 'No documented reason found'>"
        }}
    ],
    "unchanged": ["<medications that remained the same>"]
}}

Rules:
- Flag any change where documented_reason is "UNDOCUMENTED". These require clinician review.
- Match medications by normalized drug name (ignore case, brand vs generic is same drug).
- If a medication appears on both lists with identical dose/route/frequency, it is unchanged.
- Do NOT assume reasons for changes based on medical knowledge."""
