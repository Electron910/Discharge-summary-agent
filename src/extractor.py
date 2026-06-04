import json
from typing import Optional
from src.memory import (
    ExtractedField, FieldStatus, DocumentType, DocumentRecord,
    MedEntry, PendingResult, PatientWorkingMemory, ConflictRecord,
)
from src.llm_client import LLMClient
from src.prompts import (
    ANTI_FABRICATION_PREAMBLE,
    DOCUMENT_CLASSIFICATION_PROMPT,
    DEMOGRAPHICS_EXTRACTION_PROMPT,
    DIAGNOSES_EXTRACTION_PROMPT,
    HOSPITAL_COURSE_PROMPT,
    MEDICATIONS_EXTRACTION_PROMPT,
    PROCEDURES_EXTRACTION_PROMPT,
    ALLERGIES_EXTRACTION_PROMPT,
    FOLLOW_UP_EXTRACTION_PROMPT,
    PENDING_RESULTS_PROMPT,
    DISCHARGE_CONDITION_PROMPT,
    PLANNING_PROMPT,
    CROSS_CHECK_PROMPT,
    MED_RECONCILIATION_PROMPT,
)


def safe_parse_json(text: str) -> Optional[dict]:
    text = text.strip()
    if "```json" in text:
        start = text.index("```json") + 7
        end = text.index("```", start)
        text = text[start:end].strip()
    elif "```" in text:
        start = text.index("```") + 3
        end = text.index("```", start)
        text = text[start:end].strip()
    for i, ch in enumerate(text):
        if ch in ("{", "["):
            text = text[i:]
            break
    try:
        return json.loads(text, strict=False)
    except json.JSONDecodeError as e:
        print(f"JSON Parse Error: {e}\nRaw text: {text}")
        return None


def make_field(data: dict, key: str = "value", source_doc_id: str = "") -> ExtractedField:
    if not data or not isinstance(data, dict):
        return ExtractedField(status=FieldStatus.MISSING)
    value = data.get(key, "MISSING")
    if value is None or str(value).strip().upper() == "MISSING":
        return ExtractedField(status=FieldStatus.MISSING)
    if str(value).strip().upper() == "AMBIGUOUS":
        return ExtractedField(
            value=str(value),
            status=FieldStatus.AMBIGUOUS,
            source_doc_id=source_doc_id or data.get("source_doc_id", ""),
            source_quote=data.get("source_quote", ""),
        )
    if str(value).strip().upper() == "PENDING":
        return ExtractedField(
            value=str(value),
            status=FieldStatus.PENDING,
            source_doc_id=source_doc_id or data.get("source_doc_id", ""),
            source_quote=data.get("source_quote", ""),
        )
    return ExtractedField(
        value=str(value),
        status=FieldStatus.FOUND,
        source_doc_id=source_doc_id or data.get("source_doc_id", ""),
        source_quote=data.get("source_quote", ""),
        confidence=1.0,
    )


class LLMExtractor:
    def __init__(self, llm_client: LLMClient, correction_memory: str = ""):
        self.llm = llm_client
        self.correction_memory = correction_memory

    def _get_system_prompt(self) -> str:
        base = "You are a clinical data extraction assistant. You extract structured information from clinical documents with absolute fidelity to the source text."
        if self.correction_memory:
            base += f"\n\nLEARNED PREFERENCES (from prior clinician feedback):\n{self.correction_memory}"
        return base

    def classify_document(self, text_preview: str) -> tuple[DocumentType, float]:
        prompt = DOCUMENT_CLASSIFICATION_PROMPT.format(document_text=text_preview[:1000])
        try:
            response = self.llm.call(self._get_system_prompt(), prompt, json_mode=True)
            data = safe_parse_json(response)
            if data:
                doc_type_str = data.get("doc_type", "UNKNOWN")
                confidence = float(data.get("confidence", 0.5))
                try:
                    doc_type = DocumentType(doc_type_str)
                except ValueError:
                    doc_type = DocumentType.UNKNOWN
                return doc_type, confidence
        except Exception:
            pass
        return DocumentType.UNKNOWN, 0.0

    def extract_demographics(self, document_text: str,
                             doc_id: str) -> dict[str, ExtractedField]:
        prompt = DEMOGRAPHICS_EXTRACTION_PROMPT.format(
            anti_fabrication=ANTI_FABRICATION_PREAMBLE,
            document_text=document_text,
        )
        try:
            response = self.llm.call(self._get_system_prompt(), prompt, json_mode=True)
            data = safe_parse_json(response)
            if not data:
                return self._empty_demographics()
            return {
                "patient_name": make_field(data.get("patient_name", {}), source_doc_id=doc_id),
                "date_of_birth": make_field(data.get("date_of_birth", {}), source_doc_id=doc_id),
                "mrn": make_field(data.get("mrn", {}), source_doc_id=doc_id),
                "sex": make_field(data.get("sex", {}), source_doc_id=doc_id),
                "admission_date": make_field(data.get("admission_date", {}), source_doc_id=doc_id),
                "discharge_date": make_field(data.get("discharge_date", {}), source_doc_id=doc_id),
            }
        except Exception:
            return self._empty_demographics()

    def _empty_demographics(self) -> dict[str, ExtractedField]:
        return {
            "patient_name": ExtractedField(status=FieldStatus.MISSING),
            "date_of_birth": ExtractedField(status=FieldStatus.MISSING),
            "mrn": ExtractedField(status=FieldStatus.MISSING),
            "sex": ExtractedField(status=FieldStatus.MISSING),
            "admission_date": ExtractedField(status=FieldStatus.MISSING),
            "discharge_date": ExtractedField(status=FieldStatus.MISSING),
        }

    def extract_diagnoses(self, document_text: str,
                          doc_ids: list[str]) -> dict:
        prompt = DIAGNOSES_EXTRACTION_PROMPT.format(
            anti_fabrication=ANTI_FABRICATION_PREAMBLE,
            document_text=document_text,
        )
        try:
            response = self.llm.call(self._get_system_prompt(), prompt, json_mode=True)
            data = safe_parse_json(response)
            if not data:
                return {"principal": ExtractedField(status=FieldStatus.MISSING), "secondary": []}
            principal = make_field(data.get("principal_diagnosis", {}))
            secondary = []
            for dx in data.get("secondary_diagnoses", []):
                field = make_field(dx)
                if field.status == FieldStatus.FOUND:
                    secondary.append(field)
            return {"principal": principal, "secondary": secondary}
        except Exception:
            return {"principal": ExtractedField(status=FieldStatus.MISSING), "secondary": []}

    def extract_hospital_course(self, document_text: str) -> ExtractedField:
        prompt = HOSPITAL_COURSE_PROMPT.format(
            anti_fabrication=ANTI_FABRICATION_PREAMBLE,
            document_text=document_text,
        )
        try:
            response = self.llm.call(self._get_system_prompt(), prompt, json_mode=True)
            data = safe_parse_json(response)
            if not data:
                return ExtractedField(status=FieldStatus.MISSING)
            course = data.get("hospital_course", "MISSING")
            if course == "MISSING" or not course:
                return ExtractedField(status=FieldStatus.MISSING)
            gaps = data.get("gaps_noted", [])
            source_events = data.get("key_events", [])
            source_quotes = "; ".join(
                e.get("source_quote", "") for e in source_events if e.get("source_quote")
            )
            if gaps:
                course += f"\n\n[DOCUMENTATION GAPS NOTED: {'; '.join(gaps)}]"
            return ExtractedField(
                value=course,
                status=FieldStatus.FOUND,
                source_quote=source_quotes[:500] if source_quotes else "",
                confidence=0.8,
            )
        except Exception:
            return ExtractedField(status=FieldStatus.MISSING)

    def extract_medications(self, document_text: str,
                            doc_id: str) -> tuple[str, list[MedEntry]]:
        prompt = MEDICATIONS_EXTRACTION_PROMPT.format(
            anti_fabrication=ANTI_FABRICATION_PREAMBLE,
            document_text=document_text,
        )
        try:
            response = self.llm.call(self._get_system_prompt(), prompt, json_mode=True)
            data = safe_parse_json(response)
            if not data:
                return "UNKNOWN", []
            list_type = data.get("medication_list_type", "UNKNOWN")
            meds = []
            for med_data in data.get("medications", []):
                med = MedEntry(
                    drug_name=med_data.get("drug_name", "UNKNOWN"),
                    dose=med_data.get("dose") if med_data.get("dose") != "MISSING" else None,
                    route=med_data.get("route") if med_data.get("route") != "MISSING" else None,
                    frequency=med_data.get("frequency") if med_data.get("frequency") != "MISSING" else None,
                    source_doc_id=doc_id,
                )
                meds.append(med)
            return list_type, meds
        except Exception:
            return "UNKNOWN", []

    def extract_procedures(self, document_text: str) -> list[ExtractedField]:
        prompt = PROCEDURES_EXTRACTION_PROMPT.format(
            anti_fabrication=ANTI_FABRICATION_PREAMBLE,
            document_text=document_text,
        )
        try:
            response = self.llm.call(self._get_system_prompt(), prompt, json_mode=True)
            data = safe_parse_json(response)
            if not data:
                return []
            procedures = []
            for proc in data.get("procedures", []):
                name = proc.get("procedure_name", "")
                if not name or name == "MISSING":
                    continue
                date = proc.get("date", "MISSING")
                outcome = proc.get("outcome", "MISSING")
                value = f"{name}"
                if date and date != "MISSING":
                    value += f" ({date})"
                if outcome and outcome != "MISSING":
                    value += f" — {outcome}"
                procedures.append(ExtractedField(
                    value=value,
                    status=FieldStatus.FOUND,
                    source_doc_id=proc.get("source_doc_id", ""),
                    source_quote=proc.get("source_quote", ""),
                    confidence=1.0,
                ))
            return procedures
        except Exception:
            return []

    def extract_allergies(self, document_text: str) -> tuple[str, list[ExtractedField]]:
        prompt = ALLERGIES_EXTRACTION_PROMPT.format(
            anti_fabrication=ANTI_FABRICATION_PREAMBLE,
            document_text=document_text,
        )
        try:
            response = self.llm.call(self._get_system_prompt(), prompt, json_mode=True)
            data = safe_parse_json(response)
            if not data:
                return "MISSING", []
            allergy_status = data.get("allergy_status", "MISSING")
            allergies = []
            for a in data.get("allergies", []):
                allergen = a.get("allergen", "")
                if not allergen:
                    continue
                reaction = a.get("reaction", "MISSING")
                value = f"{allergen}"
                if reaction and reaction != "MISSING":
                    value += f" — Reaction: {reaction}"
                allergies.append(ExtractedField(
                    value=value,
                    status=FieldStatus.FOUND,
                    source_doc_id=a.get("source_doc_id", ""),
                    source_quote=a.get("source_quote", ""),
                    confidence=1.0,
                ))
            return allergy_status, allergies
        except Exception:
            return "MISSING", []

    def extract_follow_up(self, document_text: str) -> list[ExtractedField]:
        prompt = FOLLOW_UP_EXTRACTION_PROMPT.format(
            anti_fabrication=ANTI_FABRICATION_PREAMBLE,
            document_text=document_text,
        )
        try:
            response = self.llm.call(self._get_system_prompt(), prompt, json_mode=True)
            data = safe_parse_json(response)
            if not data:
                return []
            instructions = []
            for item in data.get("follow_up_instructions", []):
                instruction = item.get("instruction", "")
                if not instruction:
                    continue
                timeframe = item.get("timeframe", "")
                provider = item.get("provider", "")
                value = instruction
                if timeframe and timeframe != "MISSING":
                    value += f" (Timeframe: {timeframe})"
                if provider and provider != "MISSING":
                    value += f" [Provider: {provider}]"
                instructions.append(ExtractedField(
                    value=value,
                    status=FieldStatus.FOUND,
                    source_doc_id=item.get("source_doc_id", ""),
                    source_quote=item.get("source_quote", ""),
                    confidence=1.0,
                ))
            return instructions
        except Exception:
            return []

    def extract_pending_results(self, document_text: str) -> list[PendingResult]:
        prompt = PENDING_RESULTS_PROMPT.format(
            anti_fabrication=ANTI_FABRICATION_PREAMBLE,
            document_text=document_text,
        )
        try:
            response = self.llm.call(self._get_system_prompt(), prompt, json_mode=True)
            data = safe_parse_json(response)
            if not data:
                return []
            results = []
            for item in data.get("pending_results", []):
                results.append(PendingResult(
                    test_name=item.get("test_name", "Unknown"),
                    collection_date=item.get("collection_date"),
                    status="PENDING",
                    source_doc_id=item.get("source_doc_id", ""),
                ))
            return results
        except Exception:
            return []

    def extract_discharge_condition(self, document_text: str) -> ExtractedField:
        prompt = DISCHARGE_CONDITION_PROMPT.format(
            anti_fabrication=ANTI_FABRICATION_PREAMBLE,
            document_text=document_text,
        )
        try:
            response = self.llm.call(self._get_system_prompt(), prompt, json_mode=True)
            data = safe_parse_json(response)
            if not data:
                return ExtractedField(status=FieldStatus.MISSING)
            condition = data.get("discharge_condition", {})
            return make_field(condition)
        except Exception:
            return ExtractedField(status=FieldStatus.MISSING)

    def decide_next_action(self, memory: PatientWorkingMemory,
                           max_steps: int) -> dict:
        completion = memory.get_completion_summary()
        docs_summary = "\n".join(
            f"- {d.doc_id}: {d.doc_type.value} ({d.extraction_status})"
            for d in memory.documents
        )
        missing_raw = [k for k, v in completion.items()
                    if isinstance(v, str) and v in ("MISSING", "PENDING")]
        
        missing = []
        for m in missing_raw:
            if m in ("patient_name", "date_of_birth", "mrn", "sex", "admission_date", "discharge_date") and memory.sections_completed.get("demographics"):
                continue
            if m in ("principal_diagnosis", "secondary_diagnoses") and memory.sections_completed.get("diagnoses"):
                continue
            if m == "hospital_course" and memory.sections_completed.get("hospital_course"):
                continue
            if m == "discharge_condition" and memory.sections_completed.get("discharge_condition"):
                continue
            if m == "procedures" and memory.sections_completed.get("procedures"):
                continue
            if m == "allergies" and memory.sections_completed.get("allergies"):
                continue
            if m in ("admission_medications", "discharge_medications") and memory.sections_completed.get("medications"):
                continue
            if m == "follow_up_instructions" and memory.sections_completed.get("follow_up"):
                continue
            if m == "pending_results" and memory.sections_completed.get("pending_results"):
                continue
            missing.append(m)
        conflicts_summary = "\n".join(
            f"- {c.field_name}: {len(c.candidates)} conflicting values"
            for c in memory.conflicts
        ) or "None"
        flags_summary = "\n".join(
            f"- [{f.severity.value}] {f.field_name}: {f.message}"
            for f in memory.flags
        ) or "None"

        prompt = PLANNING_PROMPT.format(
            completion_summary=json.dumps(completion, indent=2),
            documents_summary=docs_summary,
            missing_sections=", ".join(missing) if missing else "None — all sections have data",
            completed_sections=", ".join([k for k, v in memory.sections_completed.items() if v]) or "None",
            conflicts_summary=conflicts_summary,
            flags_summary=flags_summary,
            step_count=memory.step_count,
            max_steps=max_steps,
        )
        try:
            response = self.llm.call(self._get_system_prompt(), prompt, json_mode=True)
            data = safe_parse_json(response)
            if data:
                return data
        except Exception:
            pass
        return {
            "action": "RENDER_FINAL",
            "rationale": "Fallback: unable to plan, rendering with available data",
            "target": "",
            "details": "",
        }

    def cross_check_fields(self, extracted_data_summary: str) -> dict:
        prompt = CROSS_CHECK_PROMPT.format(
            anti_fabrication=ANTI_FABRICATION_PREAMBLE,
            extracted_data=extracted_data_summary,
        )
        try:
            response = self.llm.call(self._get_system_prompt(), prompt, json_mode=True)
            data = safe_parse_json(response)
            if data:
                return data
        except Exception:
            pass
        return {"consistent_fields": [], "conflicts": [], "notes": "Cross-check failed"}

    def reconcile_medications(self, admission_meds: str, discharge_meds: str,
                              progress_notes: str) -> dict:
        prompt = MED_RECONCILIATION_PROMPT.format(
            anti_fabrication=ANTI_FABRICATION_PREAMBLE,
            admission_meds=admission_meds,
            discharge_meds=discharge_meds,
            progress_notes=progress_notes,
        )
        try:
            response = self.llm.call(self._get_system_prompt(), prompt, json_mode=True)
            data = safe_parse_json(response)
            if data:
                return data
        except Exception:
            pass
        return {"changes": [], "unchanged": []}
