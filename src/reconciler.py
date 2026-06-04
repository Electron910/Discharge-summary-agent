import json
from typing import Optional
from src.memory import (
    PatientWorkingMemory, ExtractedField, FieldStatus, ConflictRecord,
    MedEntry, MedChange, MedChangeType, Flag, FlagType, FlagSeverity,
)
from src.extractor import LLMExtractor


ABBREVIATION_MAP = {
    "htn": "hypertension",
    "dm": "diabetes mellitus",
    "dm2": "diabetes mellitus type 2",
    "t2dm": "diabetes mellitus type 2",
    "mi": "myocardial infarction",
    "chf": "congestive heart failure",
    "hf": "heart failure",
    "cad": "coronary artery disease",
    "copd": "chronic obstructive pulmonary disease",
    "ckd": "chronic kidney disease",
    "esrd": "end stage renal disease",
    "afib": "atrial fibrillation",
    "a-fib": "atrial fibrillation",
    "dvt": "deep vein thrombosis",
    "pe": "pulmonary embolism",
    "uti": "urinary tract infection",
    "aki": "acute kidney injury",
    "ards": "acute respiratory distress syndrome",
    "gerd": "gastroesophageal reflux disease",
    "bph": "benign prostatic hyperplasia",
    "tia": "transient ischemic attack",
    "cva": "cerebrovascular accident",
    "sob": "shortness of breath",
    "nstemi": "non-st elevation myocardial infarction",
    "stemi": "st elevation myocardial infarction",
}


def normalize_clinical_term(term: str) -> str:
    if not term:
        return ""
    normalized = term.strip().lower()
    for abbrev, full in ABBREVIATION_MAP.items():
        if normalized == abbrev:
            return full
    return normalized


def are_semantically_equivalent(term_a: str, term_b: str) -> bool:
    norm_a = normalize_clinical_term(term_a)
    norm_b = normalize_clinical_term(term_b)
    if norm_a == norm_b:
        return True
    if norm_a in norm_b or norm_b in norm_a:
        return True
    return False


class ConflictDetector:
    def __init__(self):
        self.conflicts_found: list[ConflictRecord] = []

    def check_field_consistency(self, field_name: str,
                                 values: list[ExtractedField]) -> Optional[ConflictRecord]:
        found_values = [v for v in values if v.status == FieldStatus.FOUND and v.value]
        if len(found_values) < 2:
            return None

        unique_groups = []
        for v in found_values:
            matched = False
            for group in unique_groups:
                if are_semantically_equivalent(v.value, group[0].value):
                    group.append(v)
                    matched = True
                    break
            if not matched:
                unique_groups.append([v])

        if len(unique_groups) <= 1:
            return None

        conflict = ConflictRecord(
            field_name=field_name,
            candidates=[g[0] for g in unique_groups],
        )
        self.conflicts_found.append(conflict)
        return conflict

    def detect_all_conflicts(self, memory: PatientWorkingMemory,
                              extractor: Optional[LLMExtractor] = None) -> list[ConflictRecord]:
        conflicts = []

        field_checks = [
            ("patient_name", [memory.patient_name]),
            ("date_of_birth", [memory.date_of_birth]),
            ("mrn", [memory.mrn]),
            ("admission_date", [memory.admission_date]),
            ("discharge_date", [memory.discharge_date]),
            ("principal_diagnosis", [memory.principal_diagnosis]),
            ("discharge_condition", [memory.discharge_condition]),
        ]

        for field_name, field_values in field_checks:
            all_vals = [v for v in field_values if v.status == FieldStatus.FOUND]
            if len(all_vals) >= 2:
                conflict = self.check_field_consistency(field_name, all_vals)
                if conflict:
                    conflicts.append(conflict)

        if extractor:
            extracted_summary = self._build_extraction_summary(memory)
            if extracted_summary:
                try:
                    cross_check_result = extractor.cross_check_fields(extracted_summary)
                    for c in cross_check_result.get("conflicts", []):
                        if not c.get("is_semantic_match", False):
                            field = c.get("field", "unknown")
                            val_a = ExtractedField(
                                value=c.get("value_a", ""),
                                status=FieldStatus.FOUND,
                                source_doc_id=c.get("source_a", ""),
                            )
                            val_b = ExtractedField(
                                value=c.get("value_b", ""),
                                status=FieldStatus.FOUND,
                                source_doc_id=c.get("source_b", ""),
                            )
                            existing = [cr for cr in conflicts if cr.field_name == field]
                            if not existing:
                                conflict = ConflictRecord(
                                    field_name=field,
                                    candidates=[val_a, val_b],
                                )
                                conflicts.append(conflict)
                except Exception:
                    pass

        return conflicts

    def _build_extraction_summary(self, memory: PatientWorkingMemory) -> str:
        parts = []
        for doc in memory.documents:
            if doc.extraction_status == "success" and doc.raw_text:
                parts.append(f"[Document {doc.doc_id} — {doc.doc_type.value}]")
                parts.append(doc.raw_text[:2000])
                parts.append("")
        return "\n".join(parts)


def normalize_med_name(name: str) -> str:
    return name.strip().lower().replace("-", " ").replace("_", " ")


class MedicationReconciler:
    def __init__(self):
        self.changes: list[MedChange] = []

    def reconcile(self, admission_meds: list[MedEntry],
                  discharge_meds: list[MedEntry],
                  progress_notes_text: str = "",
                  extractor: Optional[LLMExtractor] = None) -> list[MedChange]:
        changes = []

        admission_map = {}
        for med in admission_meds:
            key = normalize_med_name(med.drug_name)
            admission_map[key] = med

        discharge_map = {}
        for med in discharge_meds:
            key = normalize_med_name(med.drug_name)
            discharge_map[key] = med

        all_meds = set(list(admission_map.keys()) + list(discharge_map.keys()))

        for med_name in all_meds:
            in_admission = med_name in admission_map
            in_discharge = med_name in discharge_map

            if in_admission and not in_discharge:
                changes.append(MedChange(
                    medication=med_name,
                    change_type=MedChangeType.STOPPED,
                    admission_entry=admission_map[med_name],
                    discharge_entry=None,
                    is_undocumented=True,
                ))
            elif not in_admission and in_discharge:
                changes.append(MedChange(
                    medication=med_name,
                    change_type=MedChangeType.NEW,
                    admission_entry=None,
                    discharge_entry=discharge_map[med_name],
                    is_undocumented=True,
                ))
            elif in_admission and in_discharge:
                adm = admission_map[med_name]
                dis = discharge_map[med_name]
                if self._dose_changed(adm, dis):
                    changes.append(MedChange(
                        medication=med_name,
                        change_type=MedChangeType.DOSE_CHANGE,
                        admission_entry=adm,
                        discharge_entry=dis,
                        is_undocumented=True,
                    ))
                elif self._route_changed(adm, dis):
                    changes.append(MedChange(
                        medication=med_name,
                        change_type=MedChangeType.ROUTE_CHANGE,
                        admission_entry=adm,
                        discharge_entry=dis,
                        is_undocumented=True,
                    ))
                elif self._frequency_changed(adm, dis):
                    changes.append(MedChange(
                        medication=med_name,
                        change_type=MedChangeType.FREQUENCY_CHANGE,
                        admission_entry=adm,
                        discharge_entry=dis,
                        is_undocumented=True,
                    ))

        if extractor and progress_notes_text and changes:
            self._search_for_reasons(changes, admission_meds, discharge_meds,
                                     progress_notes_text, extractor)

        self.changes = changes
        return changes

    def _dose_changed(self, adm: MedEntry, dis: MedEntry) -> bool:
        if adm.dose and dis.dose:
            return adm.dose.strip().lower() != dis.dose.strip().lower()
        return False

    def _route_changed(self, adm: MedEntry, dis: MedEntry) -> bool:
        if adm.route and dis.route:
            return adm.route.strip().lower() != dis.route.strip().lower()
        return False

    def _frequency_changed(self, adm: MedEntry, dis: MedEntry) -> bool:
        if adm.frequency and dis.frequency:
            return adm.frequency.strip().lower() != dis.frequency.strip().lower()
        return False

    def _search_for_reasons(self, changes: list[MedChange],
                            admission_meds: list[MedEntry],
                            discharge_meds: list[MedEntry],
                            progress_notes: str,
                            extractor: LLMExtractor):
        adm_str = "\n".join(
            f"- {m.drug_name} {m.dose or ''} {m.route or ''} {m.frequency or ''}"
            for m in admission_meds
        )
        dis_str = "\n".join(
            f"- {m.drug_name} {m.dose or ''} {m.route or ''} {m.frequency or ''}"
            for m in discharge_meds
        )
        try:
            result = extractor.reconcile_medications(adm_str, dis_str, progress_notes)
            reason_map = {}
            for item in result.get("changes", []):
                med = normalize_med_name(item.get("medication", ""))
                reason = item.get("documented_reason", "UNDOCUMENTED")
                if reason and reason != "UNDOCUMENTED":
                    reason_map[med] = reason
            for change in changes:
                key = normalize_med_name(change.medication)
                if key in reason_map:
                    change.documented_reason = reason_map[key]
                    change.is_undocumented = False
        except Exception:
            pass
