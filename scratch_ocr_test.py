import os
import sys
import fitz
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv("D:/MyProjects/discharge-agent/.env")

api_key = os.getenv("LLM_API_KEY")
genai.configure(api_key=api_key)
model = genai.GenerativeModel('gemini-1.5-pro')

pdf_path = r"C:\Users\neeli\Downloads\patient 2.pdf"

print("Opening PDF...")
doc = fitz.open(pdf_path)

# Let's just do the first 2 pages to test
images = []
for i in range(min(2, len(doc))):
    page = doc[i]
    pix = page.get_pixmap(dpi=100)  # Lower DPI for smaller payload
    img_bytes = pix.tobytes("png")
    images.append({
        "mime_type": "image/png",
        "data": img_bytes
    })

print(f"Extracted {len(images)} images. Sending to Gemini...")

contents = [
    "Transcribe the clinical text from these pages precisely. Maintain formatting where possible.",
    *images
]

response = model.generate_content(contents)
print("\n--- OCR RESULT ---")
print(response.text)
