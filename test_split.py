import json
from src.ingestor import PDFIngestor
from src.llm_client import LLMClient

llm = LLMClient()
ingestor = PDFIngestor(llm_client=llm)

splits = ingestor._process_single_pdf("data/patient_002/Patient.pdf", "patient_002", 0)
for k, v in splits.items():
    print(f"Split key: {k}")
    print(f"  Pages: {v.page_count}")
    print(f"  Images: {len(v.images)}")
    print(f"  Text length: {len(v.raw_text)}")
