from src.llm_client import LLMClient
import fitz

llm = LLMClient()
doc = fitz.open("data/patient_002/Patient.pdf")
batch_images = []
for j in range(2): # Just 2 pages to be fast
    page = doc[j]
    pix = page.get_pixmap(dpi=72)
    batch_images.append(pix.tobytes("jpeg"))

text = llm.transcribe_images(batch_images)
print(text)
print("SPLITS:", len(text.split("--- PAGE BREAK ---")))
