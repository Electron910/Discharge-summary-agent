import os
import sys
import json
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.memory import (
    FieldStatus, FlagSeverity, FlagType, DocumentType, ActionEnum,
    MedChangeType, ExtractedField, ConflictRecord, Flag, ToolCallRecord,
    MedEntry, MedChange, DocumentRecord, PendingResult, PatientWorkingMemory,
)
from src.tools import ToolRegistry
from src.reconciler import (
    ConflictDetector, MedicationReconciler, normalize_clinical_term,
    are_semantically_equivalent,
)
from src.tracer import TraceEvent, TraceLogger
from src.renderer import SummaryRenderer, render_field
from src.ingestor import classify_by_keywords, classify_by_filename


class TestMemoryDataStructures(unittest.TestCase):
    def test_extracted_field_default_missing(self):
        field = ExtractedField()
        self.assertEqual(field.status, FieldStatus.MISSING)
        self.assertIsNone(field.value)

    def test_extracted_field_found(self):
        field = ExtractedField(
            value="John Doe",
            status=FieldStatus.FOUND,
            source_doc_id="doc_01",
            source_quote="Patient: John Doe",
        )
        self.assertEqual(field.status, FieldStatus.FOUND)
        d = field.to_dict()
        self.assertEqual(d["value"], "John Doe")
        self.assertEqual(d["status"], "FOUND")

    def test_patient_working_memory_init(self):
        mem = PatientWorkingMemory(patient_id="test_001")
        self.assertEqual(mem.patient_id, "test_001")
        self.assertEqual(mem.patient_name.status, FieldStatus.MISSING)
        self.assertEqual(len(mem.flags), 0)
        self.assertEqual(len(mem.conflicts), 0)

    def test_add_flag(self):
        mem = PatientWorkingMemory(patient_id="test_001")
        flag = mem.add_flag(
            FlagType.MISSING_CRITICAL,
            "allergies",
            "Allergy status not documented",
            FlagSeverity.CRITICAL,
        )
        self.assertEqual(len(mem.flags), 1)
        self.assertEqual(flag.flag_id, "FLAG-001")
        self.assertEqual(flag.severity, FlagSeverity.CRITICAL)

    def test_add_conflict(self):
        mem = PatientWorkingMemory(patient_id="test_001")
        candidates = [
            ExtractedField(value="Pneumonia", status=FieldStatus.FOUND, source_doc_id="doc_01"),
            ExtractedField(value="CHF Exacerbation", status=FieldStatus.FOUND, source_doc_id="doc_02"),
        ]
        conflict = mem.add_conflict("principal_diagnosis", candidates)
        self.assertEqual(len(mem.conflicts), 1)
        self.assertEqual(len(mem.flags), 1)
        self.assertEqual(conflict.field_name, "principal_diagnosis")

    def test_completion_summary(self):
        mem = PatientWorkingMemory(patient_id="test_001")
        mem.patient_name = ExtractedField(value="Test", status=FieldStatus.FOUND)
        summary = mem.get_completion_summary()
        self.assertEqual(summary["patient_name"], "FOUND")
        self.assertEqual(summary["date_of_birth"], "MISSING")

    def test_get_documents_by_type(self):
        mem = PatientWorkingMemory(patient_id="test_001")
        mem.documents = [
            DocumentRecord("d1", DocumentType.ADMISSION_NOTE, "p1.pdf", "text1"),
            DocumentRecord("d2", DocumentType.PROGRESS_NOTE, "p2.pdf", "text2"),
            DocumentRecord("d3", DocumentType.ADMISSION_NOTE, "p3.pdf", "text3"),
        ]
        admission = mem.get_documents_by_type(DocumentType.ADMISSION_NOTE)
        self.assertEqual(len(admission), 2)


class TestToolRegistry(unittest.TestCase):
    def setUp(self):
        self.tools = ToolRegistry(failure_rate=0.0, latency_ms=0)

    def test_drug_interaction_found(self):
        meds = [
            {"drug_name": "Warfarin"},
            {"drug_name": "Aspirin"},
        ]
        result = self.tools.check_drug_interactions(meds)
        self.assertEqual(result.status, "success")
        self.assertGreater(result.output["interactions_found"], 0)
        self.assertEqual(result.output["interactions"][0]["severity"], "HIGH")

    def test_drug_interaction_none(self):
        meds = [
            {"drug_name": "Metformin"},
            {"drug_name": "Lisinopril"},
        ]
        result = self.tools.check_drug_interactions(meds)
        self.assertEqual(result.status, "success")
        self.assertEqual(result.output["interactions_found"], 0)

    def test_flag_for_clinician_review(self):
        result = self.tools.flag_for_clinician_review(
            "principal_diagnosis", "Conflicting values", "CRITICAL"
        )
        self.assertEqual(result.status, "success")
        self.assertTrue(result.output["acknowledged"])

    def test_parse_clinical_date(self):
        result = self.tools.parse_clinical_date("01/15/2024")
        self.assertEqual(result.status, "success")
        self.assertEqual(result.output["iso_date"], "2024-01-15")

    def test_parse_ambiguous_date(self):
        result = self.tools.parse_clinical_date("not a date")
        self.assertEqual(result.status, "success")
        self.assertEqual(result.output["status"], "ambiguous")

    def test_classify_document(self):
        result = self.tools.classify_document_type(
            "ADMISSION NOTE\nChief Complaint: Chest pain\nHistory of Present Illness..."
        )
        self.assertEqual(result.status, "success")
        self.assertEqual(result.output["doc_type"], "ADMISSION_NOTE")

    def test_lookup_pending_lab(self):
        result = self.tools.lookup_pending_lab("blood culture", "2024-01-15")
        self.assertEqual(result.status, "success")
        self.assertEqual(result.output["result_status"], "PENDING")

    def test_tool_failure_simulation(self):
        fail_tools = ToolRegistry(failure_rate=1.0, latency_ms=0)
        result = fail_tools.flag_for_clinician_review("test", "test", "INFO")
        self.assertEqual(result.status, "failed")


class TestConflictDetector(unittest.TestCase):
    def test_no_conflict_same_values(self):
        detector = ConflictDetector()
        values = [
            ExtractedField(value="Hypertension", status=FieldStatus.FOUND),
            ExtractedField(value="hypertension", status=FieldStatus.FOUND),
        ]
        result = detector.check_field_consistency("diagnosis", values)
        self.assertIsNone(result)

    def test_conflict_different_values(self):
        detector = ConflictDetector()
        values = [
            ExtractedField(value="Pneumonia", status=FieldStatus.FOUND, source_doc_id="d1"),
            ExtractedField(value="CHF", status=FieldStatus.FOUND, source_doc_id="d2"),
        ]
        result = detector.check_field_consistency("diagnosis", values)
        self.assertIsNotNone(result)
        self.assertEqual(len(result.candidates), 2)

    def test_semantic_equivalence(self):
        self.assertTrue(are_semantically_equivalent("HTN", "hypertension"))
        self.assertTrue(are_semantically_equivalent("MI", "myocardial infarction"))
        self.assertFalse(are_semantically_equivalent("Pneumonia", "CHF"))


class TestMedicationReconciler(unittest.TestCase):
    def test_new_medication(self):
        reconciler = MedicationReconciler()
        admission = [MedEntry(drug_name="Metformin", dose="500mg")]
        discharge = [
            MedEntry(drug_name="Metformin", dose="500mg"),
            MedEntry(drug_name="Lisinopril", dose="10mg"),
        ]
        changes = reconciler.reconcile(admission, discharge)
        new_meds = [c for c in changes if c.change_type == MedChangeType.NEW]
        self.assertEqual(len(new_meds), 1)
        self.assertIn("lisinopril", new_meds[0].medication)

    def test_stopped_medication(self):
        reconciler = MedicationReconciler()
        admission = [
            MedEntry(drug_name="Metformin", dose="500mg"),
            MedEntry(drug_name="Aspirin", dose="81mg"),
        ]
        discharge = [MedEntry(drug_name="Metformin", dose="500mg")]
        changes = reconciler.reconcile(admission, discharge)
        stopped = [c for c in changes if c.change_type == MedChangeType.STOPPED]
        self.assertEqual(len(stopped), 1)
        self.assertIn("aspirin", stopped[0].medication)

    def test_dose_change(self):
        reconciler = MedicationReconciler()
        admission = [MedEntry(drug_name="Metformin", dose="500mg")]
        discharge = [MedEntry(drug_name="Metformin", dose="1000mg")]
        changes = reconciler.reconcile(admission, discharge)
        dose_changes = [c for c in changes if c.change_type == MedChangeType.DOSE_CHANGE]
        self.assertEqual(len(dose_changes), 1)

    def test_undocumented_flag(self):
        reconciler = MedicationReconciler()
        admission = [MedEntry(drug_name="Aspirin", dose="81mg")]
        discharge = []
        changes = reconciler.reconcile(admission, discharge)
        self.assertTrue(changes[0].is_undocumented)


class TestNormalization(unittest.TestCase):
    def test_abbreviation_expansion(self):
        self.assertEqual(normalize_clinical_term("HTN"), "hypertension")
        self.assertEqual(normalize_clinical_term("DM2"), "diabetes mellitus type 2")
        self.assertEqual(normalize_clinical_term("MI"), "myocardial infarction")

    def test_passthrough(self):
        self.assertEqual(normalize_clinical_term("Pneumonia"), "pneumonia")


class TestDocumentClassification(unittest.TestCase):
    def test_classify_admission_by_keywords(self):
        text = "ADMISSION NOTE - Chief Complaint: chest pain. History of present illness..."
        doc_type, conf = classify_by_keywords(text)
        self.assertEqual(doc_type, DocumentType.ADMISSION_NOTE)

    def test_classify_lab_by_keywords(self):
        text = "Laboratory Results: CBC, BMP, hemoglobin 12.5, creatinine 1.1"
        doc_type, conf = classify_by_keywords(text)
        self.assertEqual(doc_type, DocumentType.LAB_RESULTS)

    def test_classify_by_filename(self):
        self.assertEqual(classify_by_filename("admission_note.pdf"), DocumentType.ADMISSION_NOTE)
        self.assertEqual(classify_by_filename("progress_note_day1.pdf"), DocumentType.PROGRESS_NOTE)
        self.assertEqual(classify_by_filename("lab_results.pdf"), DocumentType.LAB_RESULTS)
        self.assertIsNone(classify_by_filename("random_file.pdf"))


class TestRenderer(unittest.TestCase):
    def test_render_missing_field(self):
        field = ExtractedField(status=FieldStatus.MISSING)
        result = render_field(field)
        self.assertIn("MISSING", result)
        self.assertIn("CLINICIAN REVIEW", result)

    def test_render_found_field(self):
        field = ExtractedField(value="John Doe", status=FieldStatus.FOUND)
        result = render_field(field)
        self.assertEqual(result, "John Doe")

    def test_render_conflicting_field(self):
        field = ExtractedField(value="Conflicted", status=FieldStatus.CONFLICTING)
        result = render_field(field)
        self.assertIn("CONFLICTING", result)

    def test_full_render(self):
        mem = PatientWorkingMemory(patient_id="test_render")
        mem.patient_name = ExtractedField(value="Jane Doe", status=FieldStatus.FOUND,
                                           source_doc_id="d1", source_quote="Name: Jane Doe")
        mem.discharge_condition = ExtractedField(value="Stable", status=FieldStatus.FOUND,
                                                  source_doc_id="d1", source_quote="Condition: Stable")
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            renderer = SummaryRenderer(tmpdir)
            md_path, json_path = renderer.render(mem)
            self.assertTrue(os.path.isfile(md_path))
            self.assertTrue(os.path.isfile(json_path))
            with open(md_path, "r", encoding="utf-8") as f:
                md_content = f.read()
            self.assertIn("Jane Doe", md_content)
            self.assertIn("DRAFT", md_content)
            self.assertIn("CLINICIAN REVIEW", md_content)


class TestTracer(unittest.TestCase):
    def test_trace_event_to_dict(self):
        event = TraceEvent(
            step_n=1,
            phase="EXTRACT",
            reasoning="Need demographics",
            action_taken="Extracting from admission note",
        )
        d = event.to_dict()
        self.assertEqual(d["step"], 1)
        self.assertEqual(d["phase"], "EXTRACT")

    def test_trace_logger(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            logger = TraceLogger("test_patient", tmpdir)
            event = TraceEvent(step_n=1, phase="TEST", action_taken="test action")
            logger.log_event(event)
            logger.flush()
            self.assertTrue(os.path.isfile(logger.jsonl_path))
            self.assertTrue(os.path.isfile(logger.summary_path))


if __name__ == "__main__":
    unittest.main()
