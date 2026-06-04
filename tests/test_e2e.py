import os
import sys
import unittest
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agent import AgentOrchestrator
from src.memory import DocumentRecord, DocumentType
from main import run_patient


class MockLLMClient:
    def call(self, system_prompt: str, user_prompt: str, json_mode: bool = False, temperature: float = 0.0) -> str:
        if json_mode:
            if "decide_next_action" in system_prompt or "decide" in user_prompt.lower():
                return '{"action": "RENDER_FINAL", "rationale": "mocking e2e", "target": "", "details": ""}'
            elif "demographics" in user_prompt.lower():
                return '{"patient_name": "John Doe", "date_of_birth": "01/01/1980", "mrn": "12345", "sex": "Male", "admission_date": "2024-01-01", "discharge_date": "2024-01-05"}'
            else:
                return '{}'
        return "mocked response"


class MockIngestor:
    def __init__(self):
        self.errors = []
        self.doc_counter = 0
        
    def ingest_patient_folder(self, folder_path: str, patient_id: str) -> list[DocumentRecord]:
        self.doc_counter += 1
        return [
            DocumentRecord(
                doc_id=f"doc_admit_{self.doc_counter}",
                doc_type=DocumentType.ADMISSION_NOTE,
                filename="admission.pdf",
                raw_text="Patient: John Doe. Admitted for chest pain. History of HTN. Meds: Aspirin 81mg."
            ),
            DocumentRecord(
                doc_id=f"doc_discharge_{self.doc_counter}",
                doc_type=DocumentType.DISCHARGE_NOTE,
                filename="discharge.pdf",
                raw_text="Patient: John Doe. Discharged stable. Continue Aspirin."
            )
        ]


class TestEndToEnd(unittest.TestCase):
    def setUp(self):
        self.data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
        self.output_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs")
        self.patient_001 = os.path.join(self.data_dir, "patient_001")
        self.patient_002 = os.path.join(self.data_dir, "patient_002")
        
        os.makedirs(self.patient_001, exist_ok=True)
        os.makedirs(self.patient_002, exist_ok=True)

    def test_e2e_no_crashes(self):
        mock_llm = MockLLMClient()
        agent = AgentOrchestrator(
            llm_client=mock_llm,
            max_steps=5,
            output_dir=self.output_dir,
            tool_failure_rate=0.0
        )
        agent.ingestor = MockIngestor()

        result1 = agent.run(self.patient_001, "patient_001")
        self.assertIsNotNone(result1)
        self.assertTrue(os.path.exists(result1["markdown_path"]))
        self.assertTrue(os.path.exists(result1["json_path"]))
        self.assertTrue(os.path.exists(result1["summary_path"]))
        
        with open(result1["json_path"], "r") as f:
            data1 = json.load(f)
        
        for key, val in data1.items():
            if isinstance(val, dict) and "status" in val and val["status"] == "MISSING":
                self.assertIsNone(val.get("value"))

        result2 = agent.run(self.patient_002, "patient_002")
        self.assertIsNotNone(result2)
        self.assertTrue(os.path.exists(result2["markdown_path"]))

if __name__ == "__main__":
    unittest.main()
