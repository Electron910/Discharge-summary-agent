import os
import json
import time
from datetime import datetime
from typing import Optional

from src.memory import (
    PatientWorkingMemory, ExtractedField, FieldStatus, DocumentType,
    ActionEnum, FlagType, FlagSeverity, MedEntry, MedChange, MedChangeType,
    PendingResult, DocumentRecord,
)
from src.ingestor import PDFIngestor
from src.extractor import LLMExtractor
from src.reconciler import ConflictDetector, MedicationReconciler
from src.tools import ToolRegistry
from src.renderer import SummaryRenderer
from src.tracer import TraceLogger, TraceEvent
from src.llm_client import LLMClient


class AgentOrchestrator:
    def __init__(self, llm_client: Optional[LLMClient] = None,
                 max_steps: int = 30,
                 output_dir: str = "outputs",
                 tool_failure_rate: float = 0.1,
                 correction_memory: str = ""):
        self.llm = llm_client or LLMClient()
        self.max_steps = max_steps
        self.output_dir = output_dir
        self.tool_failure_rate = tool_failure_rate
        self.correction_memory = correction_memory

        self.ingestor = PDFIngestor(llm_client=self.llm)
        self.extractor = LLMExtractor(self.llm, correction_memory=correction_memory)
        self.tools = ToolRegistry(failure_rate=tool_failure_rate)
        self.conflict_detector = ConflictDetector()
        self.med_reconciler = MedicationReconciler()

        self.tracer: Optional[TraceLogger] = None
        self.memory: Optional[PatientWorkingMemory] = None

    def run(self, patient_id: str, documents: list[DocumentRecord]) -> dict:
        patient_output = os.path.join(self.output_dir, patient_id)
        os.makedirs(patient_output, exist_ok=True)

        self.tracer = TraceLogger(patient_id, patient_output)
        self.memory = PatientWorkingMemory(patient_id=patient_id)

        print(f"\n{'#'*60}")
        print(f"  DISCHARGE SUMMARY AGENT — Patient: {patient_id}")
        print(f"  Max Steps: {self.max_steps}")
        print(f"{'#'*60}\n")

        try:
            self._phase_init(documents)
            self._agent_loop()
        except Exception as e:
            self._log_trace(
                "FATAL_ERROR", f"Agent loop crashed: {e}",
                "ERROR_RECOVERY", error=str(e),
            )
            self.memory.add_flag(
                FlagType.STEP_LIMIT_REACHED,
                "agent_loop",
                f"Agent encountered fatal error: {e}. Rendering partial results.",
                FlagSeverity.CRITICAL,
            )

        md_path, json_path = self._phase_render()
        self.tracer.flush()

        return {
            "patient_id": patient_id,
            "markdown_path": md_path,
            "json_path": json_path,
            "trace_path": self.tracer.jsonl_path,
            "summary_path": self.tracer.summary_path,
            "steps_taken": self.memory.step_count,
            "flags_count": len(self.memory.flags),
            "conflicts_count": len(self.memory.conflicts),
        }

    def _phase_init(self, documents: list[DocumentRecord]):
        start = time.time()
        self.memory.current_phase = "INIT"

        self.memory.documents = documents

        if not self.memory.documents:
            self.memory.add_flag(
                FlagType.DOCUMENT_UNAVAILABLE,
                "pdf_ingestion",
                "No documents provided for this patient.",
                FlagSeverity.CRITICAL,
            )
        else:
            for doc in self.memory.documents:
                if hasattr(doc, 'images') and doc.images:
                    self.memory.images.extend(doc.images)

        if self.ingestor.errors:
            for err in self.ingestor.errors:
                self.memory.add_flag(
                    FlagType.DOCUMENT_UNAVAILABLE,
                    "pdf_ingestion",
                    err,
                    FlagSeverity.WARN,
                )

        if not documents:
            self.memory.add_flag(
                FlagType.DOCUMENT_UNAVAILABLE,
                "pdf_ingestion",
                "No documents could be loaded for this patient.",
                FlagSeverity.CRITICAL,
            )

        for doc in documents:
            if doc.doc_type == DocumentType.UNKNOWN and doc.raw_text:
                try:
                    doc_type, confidence = self.extractor.classify_document(doc.raw_text[:1000])
                    if confidence > 0.3:
                        doc.doc_type = doc_type
                except Exception:
                    pass

        doc_summary = ", ".join(
            f"{d.doc_id}({d.doc_type.value})" for d in documents
        )
        duration = (time.time() - start) * 1000

        self._log_trace(
            "INIT",
            f"Loaded {len(documents)} documents",
            f"Documents classified: {doc_summary}",
            duration_ms=duration,
        )

    def _agent_loop(self):
        while self.memory.step_count < self.max_steps:
            self.memory.step_count += 1
            step_start = time.time()

            plan = self.extractor.decide_next_action(self.memory, self.max_steps)
            action = plan.get("action", "RENDER_FINAL")
            rationale = plan.get("rationale", "")
            target = plan.get("target", "")
            details = plan.get("details", "")

            try:
                action_enum = ActionEnum(action)
            except ValueError:
                action_enum = ActionEnum.RENDER_FINAL

            if action_enum == ActionEnum.RENDER_FINAL:
                self._log_trace(
                    "PLAN_COMPLETE",
                    rationale,
                    "Proceeding to render final summary",
                    duration_ms=(time.time() - step_start) * 1000,
                )
                break

            if action_enum == ActionEnum.EXTRACT_FROM_DOC:
                self._handle_extract(target, details, rationale, step_start)
            elif action_enum == ActionEnum.CROSS_CHECK:
                self._handle_cross_check(rationale, step_start)
            elif action_enum == ActionEnum.RECONCILE_MEDS:
                self._handle_med_reconciliation(rationale, step_start)
            elif action_enum == ActionEnum.CALL_TOOL:
                self._handle_tool_call(target, details, rationale, step_start)
            elif action_enum == ActionEnum.GAP_CHECK:
                self._handle_gap_check(rationale, step_start)
            elif action_enum == ActionEnum.RE_EXTRACT:
                self._handle_extract(target, details, rationale, step_start)
            elif action_enum == ActionEnum.SKIP_FIELD:
                self._log_trace(
                    "SKIP_FIELD",
                    rationale,
                    f"Skipping field: {target}",
                    duration_ms=(time.time() - step_start) * 1000,
                )

        if self.memory.step_count >= self.max_steps:
            self._log_trace(
                "STEP_LIMIT_REACHED",
                f"Hit maximum step limit of {self.max_steps}",
                "Rendering with available data",
            )
            self.memory.add_flag(
                FlagType.STEP_LIMIT_REACHED,
                "agent_loop",
                f"Step limit ({self.max_steps}) reached. Some sections may be incomplete.",
                FlagSeverity.WARN,
            )

    def _handle_extract(self, target: str, details: str, rationale: str, step_start: float):
        target_doc = None
        for doc in self.memory.documents:
            if doc.doc_id == target or target.lower() in doc.doc_id.lower():
                target_doc = doc
                break

        if not target_doc and self.memory.documents:
            details_lower = details.lower() if details else ""
            if "demo" in details_lower or "name" in details_lower or "admission" in details_lower:
                candidates = self.memory.get_documents_by_type(DocumentType.ADMISSION_NOTE)
                if not candidates:
                    candidates = self.memory.get_documents_by_type(DocumentType.DISCHARGE_NOTE)
                if candidates:
                    target_doc = candidates[0]
            elif "med" in details_lower:
                candidates = self.memory.get_documents_by_type(DocumentType.MEDICATION_RECORD)
                if candidates:
                    target_doc = candidates[0]
            elif "lab" in details_lower:
                candidates = self.memory.get_documents_by_type(DocumentType.LAB_RESULTS)
                if candidates:
                    target_doc = candidates[0]
            elif "progress" in details_lower or "course" in details_lower:
                candidates = self.memory.get_documents_by_type(DocumentType.PROGRESS_NOTE)
                if candidates:
                    target_doc = candidates[0]

            if not target_doc:
                target_doc = self.memory.documents[0]

        if not target_doc:
            self._log_trace(
                "EXTRACT", rationale,
                f"No document found for target: {target}",
                error="Document not found",
                duration_ms=(time.time() - step_start) * 1000,
            )
            return

        details_lower = details.lower() if details else ""
        extracted_anything = False

        if (any(kw in details_lower for kw in ["demo", "name", "dob", "mrn", "all", ""]) or not details) and not self.memory.sections_completed.get("demographics"):
            if self.memory.patient_name.status == FieldStatus.MISSING:
                try:
                    demographics = self.extractor.extract_demographics(
                        target_doc.raw_text, target_doc.doc_id
                    )
                    for field_name, field_val in demographics.items():
                        current = getattr(self.memory, field_name, None)
                        if current is not None and current.status == FieldStatus.MISSING:
                            setattr(self.memory, field_name, field_val)
                    extracted_anything = True
                    self.memory.sections_completed["demographics"] = True
                except Exception as e:
                    self._log_trace(
                        "EXTRACT", rationale,
                        f"Demographics extraction failed: {e}",
                        error=str(e),
                        duration_ms=(time.time() - step_start) * 1000,
                    )

        if (any(kw in details_lower for kw in ["diag", "all", ""]) or not details) and not self.memory.sections_completed.get("diagnoses"):
            if self.memory.principal_diagnosis.status == FieldStatus.MISSING:
                all_text = self._get_relevant_text([
                    DocumentType.ADMISSION_NOTE, DocumentType.PROGRESS_NOTE,
                    DocumentType.DISCHARGE_NOTE,
                ])
                if all_text:
                    try:
                        dx = self.extractor.extract_diagnoses(all_text, [])
                        if dx["principal"].status == FieldStatus.FOUND:
                            self.memory.principal_diagnosis = dx["principal"]
                        self.memory.secondary_diagnoses = dx["secondary"]
                        extracted_anything = True
                        self.memory.sections_completed["diagnoses"] = True
                    except Exception as e:
                        self._log_trace(
                            "EXTRACT", rationale,
                            f"Diagnoses extraction failed: {e}",
                            error=str(e),
                        )

        if (any(kw in details_lower for kw in ["course", "hospital", "progress", "all"])) and not self.memory.sections_completed.get("hospital_course"):
            if self.memory.hospital_course.status == FieldStatus.MISSING:
                progress_text = self._get_relevant_text([
                    DocumentType.PROGRESS_NOTE, DocumentType.ADMISSION_NOTE,
                    DocumentType.DISCHARGE_NOTE,
                ])
                if progress_text:
                    try:
                        self.memory.hospital_course = self.extractor.extract_hospital_course(
                            progress_text
                        )
                        extracted_anything = True
                        self.memory.sections_completed["hospital_course"] = True
                    except Exception:
                        pass

        if (any(kw in details_lower for kw in ["med", "medication", "drug", "all"])) and not self.memory.sections_completed.get("medications"):
            med_docs = self.memory.get_documents_by_type(DocumentType.MEDICATION_RECORD)
            for md in med_docs:
                try:
                    list_type, meds = self.extractor.extract_medications(
                        md.raw_text, md.doc_id
                    )
                    if "admission" in list_type.lower() or "admit" in md.doc_id.lower():
                        self.memory.admission_medications.extend(meds)
                    elif "discharge" in list_type.lower() or "discharge" in md.doc_id.lower():
                        self.memory.discharge_medications.extend(meds)
                    else:
                        if not self.memory.admission_medications:
                            self.memory.admission_medications.extend(meds)
                        else:
                            self.memory.discharge_medications.extend(meds)
                    extracted_anything = True
                except Exception:
                    pass

            if not med_docs:
                all_text = self.memory.get_all_text()
                if all_text:
                    try:
                        list_type, meds = self.extractor.extract_medications(
                            all_text, "all_docs"
                        )
                        if meds:
                            if not self.memory.discharge_medications:
                                self.memory.discharge_medications = meds
                            extracted_anything = True
                    except Exception:
                        pass
            self.memory.sections_completed["medications"] = True

        if (any(kw in details_lower for kw in ["proc", "procedure", "surg", "all"])) and not self.memory.sections_completed.get("procedures"):
            proc_text = self._get_relevant_text([
                DocumentType.PROGRESS_NOTE, DocumentType.ADMISSION_NOTE,
                DocumentType.DISCHARGE_NOTE,
            ])
            if proc_text:
                try:
                    self.memory.procedures = self.extractor.extract_procedures(proc_text)
                    extracted_anything = True
                    self.memory.sections_completed["procedures"] = True
                except Exception:
                    pass

        if (any(kw in details_lower for kw in ["allerg", "all"])) and not self.memory.sections_completed.get("allergies"):
            allergy_text = self._get_relevant_text([
                DocumentType.ADMISSION_NOTE, DocumentType.DISCHARGE_NOTE,
                DocumentType.MEDICATION_RECORD,
            ])
            if not allergy_text:
                allergy_text = self.memory.get_all_text()
            if allergy_text:
                try:
                    status, allergies = self.extractor.extract_allergies(allergy_text)
                    if allergies:
                        self.memory.allergies = allergies
                    elif status == "NKDA":
                        self.memory.allergies = [ExtractedField(
                            value="No Known Drug Allergies (NKDA)",
                            status=FieldStatus.FOUND,
                        )]
                    elif status == "MISSING":
                        self.memory.add_flag(
                            FlagType.MISSING_CRITICAL,
                            "allergies",
                            "Allergy status not documented in any source document. This is a critical safety gap.",
                            FlagSeverity.CRITICAL,
                        )
                    extracted_anything = True
                    self.memory.sections_completed["allergies"] = True
                except Exception:
                    pass

        if (any(kw in details_lower for kw in ["follow", "instruction", "all"])) and not self.memory.sections_completed.get("follow_up"):
            fu_text = self._get_relevant_text([
                DocumentType.DISCHARGE_NOTE, DocumentType.PROGRESS_NOTE,
            ])
            if not fu_text:
                fu_text = self.memory.get_all_text()
            if fu_text:
                try:
                    self.memory.follow_up_instructions = self.extractor.extract_follow_up(fu_text)
                    extracted_anything = True
                    self.memory.sections_completed["follow_up"] = True
                except Exception:
                    pass

        if (any(kw in details_lower for kw in ["pending", "lab", "result", "all"])) and not self.memory.sections_completed.get("pending_results"):
            lab_text = self._get_relevant_text([
                DocumentType.LAB_RESULTS, DocumentType.PROGRESS_NOTE,
                DocumentType.DISCHARGE_NOTE,
            ])
            if lab_text:
                try:
                    self.memory.pending_results = self.extractor.extract_pending_results(lab_text)
                    extracted_anything = True
                    self.memory.sections_completed["pending_results"] = True
                except Exception:
                    pass

        if (any(kw in details_lower for kw in ["condition", "discharge condition", "status", "all"])) and not self.memory.sections_completed.get("discharge_condition"):
            cond_text = self._get_relevant_text([
                DocumentType.DISCHARGE_NOTE, DocumentType.PROGRESS_NOTE,
            ])
            if not cond_text:
                cond_text = self.memory.get_all_text()
            if cond_text:
                try:
                    self.memory.discharge_condition = self.extractor.extract_discharge_condition(
                        cond_text
                    )
                    extracted_anything = True
                    self.memory.sections_completed["discharge_condition"] = True
                except Exception:
                    pass

        self._log_trace(
            "EXTRACT",
            rationale,
            f"Extracted from {target_doc.doc_id if target_doc else 'N/A'}. Details: {details}",
            duration_ms=(time.time() - step_start) * 1000,
        )

    def _handle_cross_check(self, rationale: str, step_start: float):
        conflicts = self.conflict_detector.detect_all_conflicts(
            self.memory, self.extractor
        )
        for conflict in conflicts:
            existing = [c for c in self.memory.conflicts if c.field_name == conflict.field_name]
            if not existing:
                self.memory.add_conflict(conflict.field_name, conflict.candidates)
                self.tools.flag_for_clinician_review(
                    conflict.field_name,
                    f"Conflicting values detected for {conflict.field_name}",
                    "CRITICAL",
                )

        flags_raised = [c.field_name for c in conflicts]
        self.memory.sections_completed["cross_check"] = True

        self._log_trace(
            "CROSS_CHECK",
            rationale,
            f"Found {len(conflicts)} conflicts",
            flags_raised=flags_raised,
            duration_ms=(time.time() - step_start) * 1000,
        )

    def _handle_med_reconciliation(self, rationale: str, step_start: float):
        progress_text = self._get_relevant_text([DocumentType.PROGRESS_NOTE])

        changes = self.med_reconciler.reconcile(
            self.memory.admission_medications,
            self.memory.discharge_medications,
            progress_text,
            self.extractor,
        )
        self.memory.medication_changes = changes

        undocumented = [c for c in changes if c.is_undocumented]
        for change in undocumented:
            self.memory.add_flag(
                FlagType.UNDOCUMENTED_CHANGE,
                f"medication_{change.medication}",
                f"Medication {change.change_type.value}: {change.medication} — no documented reason found",
                FlagSeverity.WARN,
            )
            self.tools.flag_for_clinician_review(
                f"medication_{change.medication}",
                f"Undocumented {change.change_type.value} for {change.medication}",
                "WARN",
            )

        self.memory.sections_completed["med_reconciliation"] = True
        flags_raised = [f"UNDOCUMENTED: {c.medication}" for c in undocumented]

        self._log_trace(
            "MED_RECONCILIATION",
            rationale,
            f"Found {len(changes)} changes, {len(undocumented)} undocumented",
            flags_raised=flags_raised,
            duration_ms=(time.time() - step_start) * 1000,
        )

    def _handle_tool_call(self, target: str, details: str, rationale: str, step_start: float):
        target_lower = target.lower() if target else ""

        if "drug" in target_lower or "interaction" in target_lower:
            meds = self.memory.discharge_medications or self.memory.admission_medications
            if meds:
                med_dicts = [m.to_dict() for m in meds]
                result = self.tools.check_drug_interactions(med_dicts)
                self.memory.tool_calls.append(result)

                if result.status == "success" and result.output:
                    interactions = result.output.get("interactions", [])
                    for interaction in interactions:
                        severity = interaction.get("severity", "LOW")
                        flag_severity = FlagSeverity.CRITICAL if severity == "HIGH" else FlagSeverity.WARN
                        self.memory.add_flag(
                            FlagType.DRUG_INTERACTION,
                            f"drug_interaction_{interaction['drug_a']}_{interaction['drug_b']}",
                            f"{interaction['description']} | Recommendation: {interaction['recommendation']}",
                            flag_severity,
                        )
                        self.tools.flag_for_clinician_review(
                            f"drug_interaction",
                            f"{interaction['drug_a']} + {interaction['drug_b']}: {interaction['description']}",
                            severity,
                        )

                    self._log_trace(
                        "TOOL_CALL",
                        rationale,
                        f"Drug interaction check: {len(interactions)} interactions found",
                        tool_called="check_drug_interactions",
                        tool_inputs={"medication_count": len(meds)},
                        tool_result=result.output,
                        flags_raised=[
                            f"{i['severity']}: {i['drug_a']} + {i['drug_b']}"
                            for i in interactions
                        ],
                        duration_ms=(time.time() - step_start) * 1000,
                    )
                elif result.status == "failed":
                    self.memory.add_flag(
                        FlagType.TOOL_FAILURE,
                        "drug_interaction_check",
                        f"Drug interaction check failed: {result.error_message}",
                        FlagSeverity.WARN,
                    )
                    self._log_trace(
                        "TOOL_CALL",
                        rationale,
                        "Drug interaction check FAILED",
                        tool_called="check_drug_interactions",
                        error=result.error_message,
                        duration_ms=(time.time() - step_start) * 1000,
                    )
            else:
                self._log_trace(
                    "TOOL_CALL",
                    rationale,
                    "No medications available for interaction check",
                    duration_ms=(time.time() - step_start) * 1000,
                )

        elif "flag" in target_lower or "review" in target_lower or "escalat" in target_lower:
            result = self.tools.flag_for_clinician_review(
                details or "general",
                rationale or "Agent-initiated escalation",
                "WARN",
            )
            self.memory.tool_calls.append(result)
            self._log_trace(
                "TOOL_CALL",
                rationale,
                f"Flagged for clinician review: {details}",
                tool_called="flag_for_clinician_review",
                tool_result=result.output,
                duration_ms=(time.time() - step_start) * 1000,
            )

        elif "pending" in target_lower or "lab" in target_lower:
            for pr in self.memory.pending_results:
                if isinstance(pr, PendingResult):
                    result = self.tools.lookup_pending_lab(pr.test_name, pr.collection_date)
                    self.memory.tool_calls.append(result)
                    if result.status == "success" and result.output:
                        pr.status = result.output.get("result_status", "PENDING")
            self._log_trace(
                "TOOL_CALL",
                rationale,
                f"Checked {len(self.memory.pending_results)} pending labs",
                tool_called="lookup_pending_lab",
                duration_ms=(time.time() - step_start) * 1000,
            )

        else:
            self._log_trace(
                "TOOL_CALL",
                rationale,
                f"Unknown tool target: {target}",
                error=f"Tool not recognized: {target}",
                duration_ms=(time.time() - step_start) * 1000,
            )

    def _handle_gap_check(self, rationale: str, step_start: float):
        completion = self.memory.get_completion_summary()
        missing = [k for k, v in completion.items()
                    if isinstance(v, str) and v == "MISSING"]

        critical_missing = []
        for field in ["allergies", "principal_diagnosis", "discharge_medications"]:
            if field in missing:
                critical_missing.append(field)
                self.memory.add_flag(
                    FlagType.MISSING_CRITICAL,
                    field,
                    f"Critical field '{field}' is missing from all source documents.",
                    FlagSeverity.CRITICAL,
                )

        self.memory.sections_completed["gap_check"] = True

        self._log_trace(
            "GAP_CHECK",
            rationale,
            f"Missing fields: {missing}. Critical: {critical_missing}",
            flags_raised=[f"MISSING_CRITICAL: {f}" for f in critical_missing],
            duration_ms=(time.time() - step_start) * 1000,
        )

    def _phase_render(self) -> tuple[str, str]:
        self._validate_source_attribution()

        patient_output = os.path.join(self.output_dir, self.memory.patient_id)
        renderer = SummaryRenderer(patient_output)
        md_path, json_path = renderer.render(self.memory)

        self._log_trace(
            "RENDER",
            "Rendering final discharge summary draft",
            f"Output: {md_path}, {json_path}",
        )

        return md_path, json_path

    def _validate_source_attribution(self):
        fields_to_check = [
            ("patient_name", self.memory.patient_name),
            ("date_of_birth", self.memory.date_of_birth),
            ("mrn", self.memory.mrn),
            ("sex", self.memory.sex),
            ("admission_date", self.memory.admission_date),
            ("discharge_date", self.memory.discharge_date),
            ("principal_diagnosis", self.memory.principal_diagnosis),
            ("hospital_course", self.memory.hospital_course),
            ("discharge_condition", self.memory.discharge_condition),
        ]
        for name, field in fields_to_check:
            if field.status == FieldStatus.FOUND and not field.source_doc_id and not field.source_quote:
                field.status = FieldStatus.MISSING
                field.value = None
                self.memory.add_flag(
                    FlagType.SAFETY_CONCERN,
                    name,
                    f"Field '{name}' had a value but no source attribution. Reset to MISSING for safety.",
                    FlagSeverity.CRITICAL,
                )

    def _get_relevant_text(self, doc_types: list[DocumentType]) -> str:
        parts = []
        for dt in doc_types:
            docs = self.memory.get_documents_by_type(dt)
            for doc in docs:
                if doc.raw_text:
                    parts.append(f"[Document: {doc.doc_id} | Type: {doc.doc_type.value}]\n{doc.raw_text}")
        if not parts:
            for doc in self.memory.documents:
                if doc.raw_text:
                    parts.append(f"[Document: {doc.doc_id} | Type: {doc.doc_type.value}]\n{doc.raw_text}")
        return "\n\n".join(parts)

    def _log_trace(self, phase: str, reasoning: str, action: str,
                   tool_called: str = None, tool_inputs: dict = None,
                   tool_result=None, flags_raised: list = None,
                   error: str = None, duration_ms: float = None):
        event = TraceEvent(
            step_n=self.memory.step_count,
            phase=phase,
            reasoning=reasoning,
            action_taken=action,
            tool_called=tool_called,
            tool_inputs=tool_inputs,
            tool_result=tool_result,
            flags_raised=flags_raised or [],
            error=error,
            duration_ms=duration_ms,
        )
        self.tracer.log_event(event)
