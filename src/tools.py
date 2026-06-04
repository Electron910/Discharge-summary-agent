import random
import time
import os
import uuid
from typing import Optional
from datetime import datetime
from src.memory import (
    ToolCallRecord, Flag, FlagType, FlagSeverity,
    PatientWorkingMemory, MedEntry,
)


DRUG_INTERACTIONS = {
    ("warfarin", "aspirin"): {
        "severity": "HIGH",
        "description": "Increased bleeding risk. Concurrent use of warfarin and aspirin significantly increases the risk of major bleeding events including GI hemorrhage.",
        "recommendation": "Monitor INR closely. Consider GI prophylaxis. Clinician review required.",
    },
    ("warfarin", "ibuprofen"): {
        "severity": "HIGH",
        "description": "Increased bleeding risk. NSAIDs potentiate warfarin's anticoagulant effect and increase GI bleeding risk.",
        "recommendation": "Avoid combination if possible. If necessary, monitor INR frequently.",
    },
    ("warfarin", "naproxen"): {
        "severity": "HIGH",
        "description": "Increased bleeding risk. NSAID-warfarin interaction increases hemorrhagic risk.",
        "recommendation": "Avoid combination. Use acetaminophen for pain if possible.",
    },
    ("metformin", "iodinated contrast"): {
        "severity": "MEDIUM",
        "description": "Risk of lactic acidosis. Metformin should be held before and after iodinated contrast administration.",
        "recommendation": "Hold metformin 48 hours before and after contrast. Monitor renal function.",
    },
    ("lisinopril", "spironolactone"): {
        "severity": "MEDIUM",
        "description": "Risk of hyperkalemia. ACE inhibitors combined with potassium-sparing diuretics increase potassium levels.",
        "recommendation": "Monitor serum potassium regularly. Consider dose adjustment.",
    },
    ("lisinopril", "potassium chloride"): {
        "severity": "MEDIUM",
        "description": "Risk of hyperkalemia. ACE inhibitor with potassium supplementation may cause dangerous potassium elevation.",
        "recommendation": "Monitor serum potassium closely. Adjust supplementation as needed.",
    },
    ("enalapril", "spironolactone"): {
        "severity": "MEDIUM",
        "description": "Risk of hyperkalemia. ACE inhibitor and potassium-sparing diuretic combination.",
        "recommendation": "Monitor serum potassium regularly.",
    },
    ("sertraline", "ibuprofen"): {
        "severity": "MEDIUM",
        "description": "Increased bleeding risk. SSRIs impair platelet function; combined with NSAIDs increases GI bleeding risk.",
        "recommendation": "Consider GI prophylaxis with PPI. Monitor for bleeding signs.",
    },
    ("fluoxetine", "aspirin"): {
        "severity": "MEDIUM",
        "description": "Increased bleeding risk. SSRI-antiplatelet combination increases hemorrhagic risk.",
        "recommendation": "Monitor for signs of bleeding. Consider GI protection.",
    },
    ("simvastatin", "amlodipine"): {
        "severity": "LOW",
        "description": "Increased risk of myopathy. Amlodipine increases simvastatin levels. Simvastatin dose should not exceed 20mg with amlodipine.",
        "recommendation": "Limit simvastatin to 20mg daily or switch to alternative statin.",
    },
    ("metoprolol", "verapamil"): {
        "severity": "HIGH",
        "description": "Risk of severe bradycardia and heart block. Both agents suppress cardiac conduction.",
        "recommendation": "Avoid combination. If necessary, monitor ECG and heart rate closely.",
    },
    ("clopidogrel", "omeprazole"): {
        "severity": "MEDIUM",
        "description": "Reduced clopidogrel efficacy. Omeprazole inhibits CYP2C19, reducing conversion of clopidogrel to active metabolite.",
        "recommendation": "Consider switching to pantoprazole which has less CYP2C19 inhibition.",
    },
}


class ToolRegistry:
    def __init__(self, failure_rate: Optional[float] = None,
                 latency_ms: Optional[int] = None):
        self.failure_rate = failure_rate if failure_rate is not None else float(
            os.getenv("TOOL_FAILURE_RATE", "0.1")
        )
        self.latency_ms = latency_ms if latency_ms is not None else int(
            os.getenv("TOOL_LATENCY_MS", "100")
        )
        self.call_log: list[ToolCallRecord] = []

    def _simulate_conditions(self) -> bool:
        if self.latency_ms > 0:
            time.sleep(self.latency_ms / 1000.0)
        if random.random() < self.failure_rate:
            return False
        return True

    def _execute_with_retry(self, tool_name: str, inputs: dict,
                            func, max_retries: int = 2) -> ToolCallRecord:
        record = ToolCallRecord(tool_name=tool_name, inputs=inputs)
        for attempt in range(max_retries):
            record.attempt_count = attempt + 1
            if self._simulate_conditions():
                try:
                    result = func(inputs)
                    record.output = result
                    record.status = "success"
                    self.call_log.append(record)
                    return record
                except Exception as e:
                    record.error_message = str(e)
                    record.status = "error"
            else:
                record.status = "timeout"
                record.error_message = f"Simulated failure on attempt {attempt + 1}"

            if attempt < max_retries - 1:
                time.sleep(1)

        record.status = "failed"
        if not record.error_message:
            record.error_message = f"Tool {tool_name} failed after {max_retries} attempts"
        self.call_log.append(record)
        return record

    def check_drug_interactions(self, medications: list[dict]) -> ToolCallRecord:
        def _check(inputs):
            med_names = [m.get("drug_name", "").strip().lower() for m in inputs.get("medications", [])]
            interactions = []
            checked_pairs = set()
            for i, name_a in enumerate(med_names):
                for j, name_b in enumerate(med_names):
                    if i >= j:
                        continue
                    pair = tuple(sorted([name_a, name_b]))
                    if pair in checked_pairs:
                        continue
                    checked_pairs.add(pair)
                    for (drug_a, drug_b), interaction in DRUG_INTERACTIONS.items():
                        if (drug_a in name_a or name_a in drug_a) and \
                           (drug_b in name_b or name_b in drug_b):
                            interactions.append({
                                "drug_a": name_a,
                                "drug_b": name_b,
                                "severity": interaction["severity"],
                                "description": interaction["description"],
                                "recommendation": interaction["recommendation"],
                            })
                        elif (drug_b in name_a or name_a in drug_b) and \
                             (drug_a in name_b or name_b in drug_a):
                            interactions.append({
                                "drug_a": name_a,
                                "drug_b": name_b,
                                "severity": interaction["severity"],
                                "description": interaction["description"],
                                "recommendation": interaction["recommendation"],
                            })
            return {
                "status": "success",
                "interactions_found": len(interactions),
                "interactions": interactions,
                "medications_checked": len(med_names),
            }

        return self._execute_with_retry(
            "check_drug_interactions",
            {"medications": medications},
            _check,
        )

    def flag_for_clinician_review(self, field_name: str, reason: str,
                                  severity: str) -> ToolCallRecord:
        def _flag(inputs):
            flag_id = f"CLN-{uuid.uuid4().hex[:8].upper()}"
            return {
                "status": "success",
                "flag_id": flag_id,
                "field": inputs["field_name"],
                "reason": inputs["reason"],
                "severity": inputs["severity"],
                "acknowledged": True,
                "timestamp": datetime.now().isoformat(),
            }

        return self._execute_with_retry(
            "flag_for_clinician_review",
            {"field_name": field_name, "reason": reason, "severity": severity},
            _flag,
        )

    def parse_clinical_date(self, raw_date: str) -> ToolCallRecord:
        def _parse(inputs):
            from datetime import datetime as dt
            raw = inputs["raw_date"].strip()
            formats = [
                "%Y-%m-%d", "%m/%d/%Y", "%m/%d/%y", "%d/%m/%Y",
                "%B %d, %Y", "%b %d, %Y", "%d %B %Y", "%d %b %Y",
                "%Y%m%d", "%m-%d-%Y", "%d-%m-%Y",
            ]
            for fmt in formats:
                try:
                    parsed = dt.strptime(raw, fmt)
                    return {
                        "status": "success",
                        "iso_date": parsed.strftime("%Y-%m-%d"),
                        "original": raw,
                    }
                except ValueError:
                    continue
            return {
                "status": "ambiguous",
                "iso_date": None,
                "original": raw,
                "message": "Could not parse date format",
            }

        return self._execute_with_retry(
            "parse_clinical_date",
            {"raw_date": raw_date},
            _parse,
        )

    def classify_document_type(self, text_preview: str) -> ToolCallRecord:
        def _classify(inputs):
            text = inputs["text_preview"].lower()
            keywords = {
                "ADMISSION_NOTE": ["admission", "admitted", "chief complaint", "history of present illness", "hpi", "admitting diagnosis"],
                "PROGRESS_NOTE": ["progress note", "daily note", "hospital day", "overnight events", "assessment and plan", "subjective"],
                "LAB_RESULTS": ["laboratory", "lab results", "cbc", "bmp", "cmp", "hemoglobin", "white blood cell", "creatinine", "glucose"],
                "MEDICATION_RECORD": ["medication list", "medications", "drug", "dose", "frequency", "route", "med rec", "pharmacy"],
                "DISCHARGE_NOTE": ["discharge", "discharged", "discharge summary", "discharge instructions", "discharge diagnosis"],
            }
            scores = {}
            for doc_type, words in keywords.items():
                score = sum(1 for w in words if w in text)
                scores[doc_type] = score
            best_type = max(scores, key=scores.get)
            best_score = scores[best_type]
            if best_score == 0:
                best_type = "UNKNOWN"
            return {
                "status": "success",
                "doc_type": best_type,
                "confidence": min(best_score / 3.0, 1.0),
                "scores": scores,
            }

        return self._execute_with_retry(
            "classify_document_type",
            {"text_preview": text_preview[:1000]},
            _classify,
        )

    def lookup_pending_lab(self, test_name: str,
                           collection_date: Optional[str] = None) -> ToolCallRecord:
        def _lookup(inputs):
            pending_tests = [
                "blood culture", "urine culture", "culture", "sensitivity",
                "pathology", "biopsy", "cytology", "hba1c",
            ]
            test = inputs["test_name"].lower()
            is_pending = any(p in test for p in pending_tests)
            if is_pending:
                return {
                    "status": "success",
                    "test_name": inputs["test_name"],
                    "result_status": "PENDING",
                    "estimated_completion": "48-72 hours from collection",
                    "message": "Result not yet available in laboratory system",
                }
            return {
                "status": "success",
                "test_name": inputs["test_name"],
                "result_status": "NOT_FOUND",
                "message": "No pending result found for this test",
            }

        return self._execute_with_retry(
            "lookup_pending_lab",
            {"test_name": test_name, "collection_date": collection_date},
            _lookup,
        )
