from src.ingestor import extract_text_from_pdf
page_texts, count, tables = extract_text_from_pdf("data/patient_002/Patient.pdf")
print("Native extraction")
print("Count:", count)
print("Page texts length:", len(page_texts))
for i, t in enumerate(page_texts):
    print(f"Page {i} length: {len(t)}")
