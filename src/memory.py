from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Any
from datetime import datetime


class FieldStatus(Enum):
    FOUND = "FOUND"
    MISSING = "MISSING"
    CONFLICTING = "CONFLICTING"
    PENDING = "PENDING"
    AMBIGUOUS = "AMBIGUOUS"
    TOOL_UNAVAILABLE = "TOOL_UNAVAILABLE"


class FlagSeverity(Enum):
    INFO = "INFO"
    WARN = "WARN"
    CRITICAL = "CRITICAL"


class FlagType(Enum):
    CONFLICT = "CONFLICT"
    UNDOCUMENTED_CHANGE = "UNDOCUMENTED_CHANGE"
    MISSING_CRITICAL = "MISSING_CRITICAL"
    DRUG_INTERACTION = "DRUG_INTERACTION"
    PENDING_RESULT = "PENDING_RESULT"
    TOOL_FAILURE = "TOOL_FAILURE"
    DOCUMENT_UNAVAILABLE = "DOCUMENT_UNAVAILABLE"
    SAFETY_CONCERN = "SAFETY_CONCERN"
    STEP_LIMIT_REACHED = "STEP_LIMIT_REACHED"


class DocumentType(Enum):
    ADMISSION_NOTE = "ADMISSION_NOTE"
    PROGRESS_NOTE = "PROGRESS_NOTE"
    LAB_RESULTS = "LAB_RESULTS"
    MEDICATION_RECORD = "MEDICATION_RECORD"
    DISCHARGE_NOTE = "DISCHARGE_NOTE"
    UNKNOWN = "UNKNOWN"


class ActionEnum(Enum):
    EXTRACT_FROM_DOC = "EXTRACT_FROM_DOC"
    CROSS_CHECK = "CROSS_CHECK"
    RECONCILE_MEDS = "RECONCILE_MEDS"
    CALL_TOOL = "CALL_TOOL"
    RENDER_FINAL = "RENDER_FINAL"
    SKIP_FIELD = "SKIP_FIELD"
    RE_EXTRACT = "RE_EXTRACT"
    GAP_CHECK = "GAP_CHECK"


class MedChangeType(Enum):
    NEW = "NEW"
    STOPPED = "STOPPED"
    DOSE_CHANGE = "DOSE_CHANGE"
    ROUTE_CHANGE = "ROUTE_CHANGE"
    FREQUENCY_CHANGE = "FREQUENCY_CHANGE"
    UNCHANGED = "UNCHANGED"


@dataclass
class ExtractedField:
    value: Optional[str] = None
    status: FieldStatus = FieldStatus.MISSING
    source_doc_id: Optional[str] = None
    source_quote: Optional[str] = None
    confidence: float = 0.0

    def to_dict(self) -> dict:
        return {
            "value": self.value,
            "status": self.status.value,
            "source_doc_id": self.source_doc_id,
            "source_quote": self.source_quote,
            "confidence": self.confidence,
        }


@dataclass
class ConflictRecord:
    field_name: str
    candidates: list = field(default_factory=list)
    resolution: str = "NONE"

    def to_dict(self) -> dict:
        return {
            "field": self.field_name,
            "candidates": [c.to_dict() if hasattr(c, "to_dict") else c for c in self.candidates],
            "resolution": self.resolution,
        }


@dataclass
class Flag:
    flag_type: FlagType
    field_name: str
    message: str
    severity: FlagSeverity
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    flag_id: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "flag_type": self.flag_type.value,
            "field": self.field_name,
            "message": self.message,
            "severity": self.severity.value,
            "timestamp": self.timestamp,
            "flag_id": self.flag_id,
        }


@dataclass
class ToolCallRecord:
    tool_name: str
    inputs: dict = field(default_factory=dict)
    output: Optional[dict] = None
    status: str = "pending"
    attempt_count: int = 0
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    error_message: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "tool_name": self.tool_name,
            "inputs": self.inputs,
            "output": self.output,
            "status": self.status,
            "attempt_count": self.attempt_count,
            "timestamp": self.timestamp,
            "error_message": self.error_message,
        }


@dataclass
class MedEntry:
    drug_name: str
    dose: Optional[str] = None
    route: Optional[str] = None
    frequency: Optional[str] = None
    source_doc_id: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "drug_name": self.drug_name,
            "dose": self.dose,
            "route": self.route,
            "frequency": self.frequency,
            "source_doc_id": self.source_doc_id,
        }

    def normalized_name(self) -> str:
        return self.drug_name.strip().lower()


@dataclass
class MedChange:
    medication: str
    change_type: MedChangeType
    admission_entry: Optional[MedEntry] = None
    discharge_entry: Optional[MedEntry] = None
    documented_reason: Optional[str] = None
    is_undocumented: bool = False

    def to_dict(self) -> dict:
        return {
            "medication": self.medication,
            "change_type": self.change_type.value,
            "admission_entry": self.admission_entry.to_dict() if self.admission_entry else None,
            "discharge_entry": self.discharge_entry.to_dict() if self.discharge_entry else None,
            "documented_reason": self.documented_reason,
            "is_undocumented": self.is_undocumented,
        }


@dataclass
class EmbeddedImage:
    image_path: str
    description: str
    source_doc_id: str
    page_num: int = 0

    def to_dict(self) -> dict:
        return {
            "image_path": self.image_path,
            "description": self.description,
            "source_doc_id": self.source_doc_id,
            "page_num": self.page_num,
        }


@dataclass
class DocumentRecord:
    doc_id: str
    doc_type: DocumentType
    file_path: str
    raw_text: str
    page_count: int = 0
    extraction_status: str = "pending"
    has_tables: bool = False
    images: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "doc_type": self.doc_type.value,
            "file_path": self.file_path,
            "page_count": self.page_count,
            "extraction_status": self.extraction_status,
            "has_tables": self.has_tables,
            "text_length": len(self.raw_text),
            "images": [img.to_dict() for img in self.images],
        }


@dataclass
class PendingResult:
    test_name: str
    collection_date: Optional[str] = None
    status: str = "PENDING"
    source_doc_id: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "test_name": self.test_name,
            "collection_date": self.collection_date,
            "status": self.status,
            "source_doc_id": self.source_doc_id,
        }


@dataclass
class PatientWorkingMemory:
    patient_id: str
    documents: list = field(default_factory=list)

    patient_name: ExtractedField = field(default_factory=ExtractedField)
    date_of_birth: ExtractedField = field(default_factory=ExtractedField)
    mrn: ExtractedField = field(default_factory=ExtractedField)
    sex: ExtractedField = field(default_factory=ExtractedField)
    admission_date: ExtractedField = field(default_factory=ExtractedField)
    discharge_date: ExtractedField = field(default_factory=ExtractedField)

    principal_diagnosis: ExtractedField = field(default_factory=ExtractedField)
    secondary_diagnoses: list = field(default_factory=list)
    hospital_course: ExtractedField = field(default_factory=ExtractedField)
    procedures: list = field(default_factory=list)
    allergies: list = field(default_factory=list)
    discharge_condition: ExtractedField = field(default_factory=ExtractedField)

    admission_medications: list = field(default_factory=list)
    discharge_medications: list = field(default_factory=list)
    medication_changes: list = field(default_factory=list)

    follow_up_instructions: list = field(default_factory=list)
    pending_results: list = field(default_factory=list)

    conflicts: list = field(default_factory=list)
    flags: list = field(default_factory=list)

    tool_calls: list = field(default_factory=list)
    images: list = field(default_factory=list)

    sections_completed: dict = field(default_factory=dict)
    current_phase: str = "INIT"
    step_count: int = 0

    def add_flag(self, flag_type: FlagType, field_name: str, message: str,
                 severity: FlagSeverity) -> Flag:
        f = Flag(
            flag_type=flag_type,
            field_name=field_name,
            message=message,
            severity=severity,
            flag_id=f"FLAG-{len(self.flags) + 1:03d}",
        )
        self.flags.append(f)
        return f

    def add_conflict(self, field_name: str, candidates: list) -> ConflictRecord:
        c = ConflictRecord(field_name=field_name, candidates=candidates)
        self.conflicts.append(c)
        self.add_flag(
            FlagType.CONFLICT,
            field_name,
            f"Conflicting values found for {field_name}",
            FlagSeverity.CRITICAL,
        )
        return c

    def get_documents_by_type(self, doc_type: DocumentType) -> list:
        return [d for d in self.documents if d.doc_type == doc_type]

    def get_all_text(self) -> str:
        return "\n\n".join(
            f"[Document: {d.doc_id} | Type: {d.doc_type.value}]\n{d.raw_text}"
            for d in self.documents
        )

    def get_critical_flags(self) -> list:
        return [f for f in self.flags if f.severity == FlagSeverity.CRITICAL]

    def get_completion_summary(self) -> dict:
        required_fields = {
            "patient_name": self.patient_name,
            "date_of_birth": self.date_of_birth,
            "mrn": self.mrn,
            "sex": self.sex,
            "admission_date": self.admission_date,
            "discharge_date": self.discharge_date,
            "principal_diagnosis": self.principal_diagnosis,
            "hospital_course": self.hospital_course,
            "discharge_condition": self.discharge_condition,
        }
        summary = {}
        for name, f in required_fields.items():
            summary[name] = f.status.value
        summary["secondary_diagnoses"] = "FOUND" if self.secondary_diagnoses else "MISSING"
        summary["procedures"] = "FOUND" if self.procedures else "MISSING"
        summary["allergies"] = "FOUND" if self.allergies else "MISSING"
        summary["admission_medications"] = "FOUND" if self.admission_medications else "MISSING"
        summary["discharge_medications"] = "FOUND" if self.discharge_medications else "MISSING"
        summary["follow_up_instructions"] = "FOUND" if self.follow_up_instructions else "MISSING"
        summary["pending_results"] = "FOUND" if self.pending_results else "N/A"
        summary["conflicts_count"] = len(self.conflicts)
        summary["flags_count"] = len(self.flags)
        summary["critical_flags_count"] = len(self.get_critical_flags())
        return summary

    def to_dict(self) -> dict:
        return {
            "patient_id": self.patient_id,
            "documents": [d.to_dict() for d in self.documents],
            "demographics": {
                "patient_name": self.patient_name.to_dict(),
                "date_of_birth": self.date_of_birth.to_dict(),
                "mrn": self.mrn.to_dict(),
                "sex": self.sex.to_dict(),
                "admission_date": self.admission_date.to_dict(),
                "discharge_date": self.discharge_date.to_dict(),
            },
            "principal_diagnosis": self.principal_diagnosis.to_dict(),
            "secondary_diagnoses": [d.to_dict() for d in self.secondary_diagnoses],
            "hospital_course": self.hospital_course.to_dict(),
            "procedures": [p.to_dict() for p in self.procedures],
            "allergies": [a.to_dict() for a in self.allergies],
            "discharge_condition": self.discharge_condition.to_dict(),
            "admission_medications": [m.to_dict() for m in self.admission_medications],
            "discharge_medications": [m.to_dict() for m in self.discharge_medications],
            "medication_changes": [m.to_dict() for m in self.medication_changes],
            "follow_up_instructions": [f.to_dict() for f in self.follow_up_instructions],
            "pending_results": [p.to_dict() for p in self.pending_results],
            "conflicts": [c.to_dict() for c in self.conflicts],
            "flags": [f.to_dict() for f in self.flags],
            "tool_calls": [t.to_dict() for t in self.tool_calls],
            "images": [i.to_dict() for i in self.images],
            "completion_summary": self.get_completion_summary(),
            "current_phase": self.current_phase,
            "step_count": self.step_count,
        }
