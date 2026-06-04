import os
import glob
from typing import Optional
from src.memory import DocumentRecord, DocumentType, PatientWorkingMemory, EmbeddedImage


KEYWORD_CLASSIFICATION = {
    DocumentType.ADMISSION_NOTE: [
        "admission", "admitted", "chief complaint", "history of present illness",
        "hpi", "admitting diagnosis", "reason for admission",
    ],
    DocumentType.PROGRESS_NOTE: [
        "progress note", "daily note", "hospital day", "overnight events",
        "assessment and plan", "subjective", "interval history",
    ],
    DocumentType.LAB_RESULTS: [
        "laboratory", "lab results", "cbc", "bmp", "cmp", "hemoglobin",
        "white blood cell", "creatinine", "glucose", "lab report",
    ],
    DocumentType.MEDICATION_RECORD: [
        "medication list", "medication record", "medications on admission",
        "discharge medications", "med rec", "pharmacy", "drug list",
    ],
    DocumentType.DISCHARGE_NOTE: [
        "discharge summary", "discharge instructions", "discharged to",
        "discharge diagnosis", "discharge condition", "discharge plan",
    ],
}


def classify_by_keywords(text: str) -> tuple[DocumentType, float]:
    text_lower = text.lower()
    scores = {}
    for doc_type, keywords in KEYWORD_CLASSIFICATION.items():
        score = sum(1 for kw in keywords if kw in text_lower)
        scores[doc_type] = score
    if not scores:
        return DocumentType.UNKNOWN, 0.0
    best_type = max(scores, key=scores.get)
    best_score = scores[best_type]
    if best_score == 0:
        return DocumentType.UNKNOWN, 0.0
    confidence = min(best_score / 3.0, 1.0)
    return best_type, confidence


def classify_by_filename(filename: str) -> Optional[DocumentType]:
    name = filename.lower()
    mapping = {
        "admission": DocumentType.ADMISSION_NOTE,
        "admit": DocumentType.ADMISSION_NOTE,
        "progress": DocumentType.PROGRESS_NOTE,
        "daily": DocumentType.PROGRESS_NOTE,
        "lab": DocumentType.LAB_RESULTS,
        "laboratory": DocumentType.LAB_RESULTS,
        "medication": DocumentType.MEDICATION_RECORD,
        "med_rec": DocumentType.MEDICATION_RECORD,
        "meds": DocumentType.MEDICATION_RECORD,
        "discharge": DocumentType.DISCHARGE_NOTE,
    }
    for keyword, doc_type in mapping.items():
        if keyword in name:
            return doc_type
    return None


def extract_text_from_pdf(file_path: str) -> tuple[list[str], int, bool]:
    try:
        import pdfplumber
        text_parts = []
        has_tables = False
        with pdfplumber.open(file_path) as pdf:
            page_count = len(pdf.pages)
            for page in pdf.pages:
                page_texts = []
                page_text = page.extract_text()
                if page_text:
                    page_texts.append(page_text)
                tables = page.extract_tables()
                if tables:
                    has_tables = True
                    for table in tables:
                        for row in table:
                            if row:
                                row_text = " | ".join(
                                    str(cell) if cell else "" for cell in row
                                )
                                page_texts.append(row_text)
                text_parts.append("\n".join(page_texts))
        if any(t.strip() for t in text_parts):
            return text_parts, page_count, has_tables
    except Exception:
        pass

    try:
        import fitz
        doc = fitz.open(file_path)
        page_count = len(doc)
        text_parts = []
        for page in doc:
            text_parts.append(page.get_text() or "")
        doc.close()
        if any(t.strip() for t in text_parts):
            return text_parts, page_count, False
    except Exception:
        pass

    return [], 0, False


class PDFIngestor:
    def __init__(self, llm_client=None):
        self.errors: list[str] = []
        self.llm_client = llm_client

    def ingest_patient_folder(self, folder_path: str, patient_id: str) -> dict[str, list[DocumentRecord]]:
        if not os.path.isdir(folder_path):
            self.errors.append(f"Folder not found: {folder_path}")
            return {}

        pdf_files = glob.glob(os.path.join(folder_path, "*.pdf"))
        pdf_files.extend(glob.glob(os.path.join(folder_path, "*.PDF")))
        pdf_files = list(set(pdf_files))

        if not pdf_files:
            self.errors.append(f"No PDF files found in {folder_path}")
            return {}

        # Dictionary mapping sub_patient_id -> list of DocumentRecord
        patient_documents = {}

        for i, pdf_path in enumerate(sorted(pdf_files)):
            splits = self._process_single_pdf(pdf_path, patient_id, i)
            for sub_id, doc in splits.items():
                if sub_id not in patient_documents:
                    patient_documents[sub_id] = []
                patient_documents[sub_id].append(doc)

        return patient_documents

    def _process_single_pdf(self, pdf_path: str, patient_id: str,
                            index: int) -> dict[str, DocumentRecord]:
        filename = os.path.basename(pdf_path)
        base_doc_id = f"{patient_id}_doc_{index:02d}_{os.path.splitext(filename)[0]}"

        extracted_images = []
        try:
            import fitz
            from PIL import Image, ImageStat
            import io
            
            doc = fitz.open(pdf_path)
            # Temporarily save images to a common outputs folder, they can be referenced absolutely
            images_dir = os.path.join("outputs", patient_id, "images")
            os.makedirs(images_dir, exist_ok=True)
            
            for p_num, page in enumerate(doc):
                for img_idx, img in enumerate(page.get_images(full=True)):
                    xref = img[0]
                    base_image = doc.extract_image(xref)
                    image_bytes = base_image["image"]
                    image_ext = base_image["ext"]
                    
                    if len(image_bytes) < 5000:
                        continue
                        
                    try:
                        pil_img = Image.open(io.BytesIO(image_bytes))
                        stat = ImageStat.Stat(pil_img)
                        is_blank = all(s < 2.0 for s in stat.stddev) if isinstance(stat.stddev, list) else stat.stddev < 2.0
                        if is_blank:
                            continue
                    except Exception:
                        pass
                        
                    img_filename = f"{base_doc_id}_p{p_num}_i{img_idx}.{image_ext}"
                    img_path = os.path.join(images_dir, img_filename)
                    
                    with open(img_path, "wb") as f:
                        f.write(image_bytes)
                        
                    desc = "No description available."
                    if self.llm_client:
                        print(f"  Analyzing embedded image {img_filename}...")
                        desc = self.llm_client.describe_image(image_bytes, image_ext)
                        
                    extracted_images.append(EmbeddedImage(
                        image_path=img_path,
                        description=desc,
                        source_doc_id=base_doc_id, # Will be updated during split
                        page_num=p_num
                    ))
            doc.close()
        except Exception as e:
            self.errors.append(f"Failed to extract embedded images from {filename}: {e}")

        page_texts, page_count, has_tables = extract_text_from_pdf(pdf_path)

        total_text_length = sum(len(t.strip()) for t in page_texts)
        if total_text_length < 50 and self.llm_client and self.llm_client.provider == "gemini":
            print(f"Triggering OCR fallback for {filename}...")
            try:
                import fitz
                doc = fitz.open(pdf_path)
                page_count = len(doc)
                
                batch_size = 40
                ocr_page_texts = []
                for i in range(0, page_count, batch_size):
                    print(f"  OCR batch {i//batch_size + 1}/{(page_count+batch_size-1)//batch_size}")
                    batch_images = []
                    for j in range(i, min(i + batch_size, page_count)):
                        page = doc[j]
                        pix = page.get_pixmap(dpi=72)
                        batch_images.append(pix.tobytes("jpeg"))
                    
                    batch_texts = self.llm_client.transcribe_images(batch_images)
                    if batch_texts:
                        ocr_page_texts.extend([p.strip() for p in batch_texts if p.strip()])
                
                if ocr_page_texts:
                    page_texts = ocr_page_texts
                    has_tables = True
                doc.close()
            except Exception as e:
                self.errors.append(f"OCR failed for {filename}: {e}")

        splits = {}
        if not page_texts:
            self.errors.append(f"Could not extract text from {filename} natively or via OCR")
            splits[patient_id] = DocumentRecord(
                doc_id=base_doc_id,
                doc_type=DocumentType.UNKNOWN,
                file_path=pdf_path,
                raw_text="",
                page_count=page_count,
                extraction_status="failed",
                has_tables=False,
                images=extracted_images,
            )
            return splits

        boundaries = [{"patient_name": patient_id, "start_page": 0, "end_page": len(page_texts) - 1}]
        if self.llm_client:
            print(f"  Detecting patient boundaries for {filename}...")
            detected = self.llm_client.detect_patient_boundaries(page_texts)
            if detected:
                boundaries = detected

        import re
        for b in boundaries:
            start = b.get("start_page", 0)
            end = b.get("end_page", len(page_texts) - 1)
            pname = b.get("patient_name", "Unknown")
            
            pname_safe = re.sub(r'[^a-zA-Z0-9]', '_', pname).strip('_')
            if not pname_safe or pname_safe.lower() == "unknown":
                sub_id = patient_id
            else:
                sub_id = f"{patient_id}_{pname_safe}"
                
            sub_doc_id = f"{sub_id}_doc_{index:02d}_{os.path.splitext(filename)[0]}"
            
            sub_text = "\n".join(page_texts[start:end+1])
            
            sub_images = []
            for img in extracted_images:
                if start <= img.page_num <= end:
                    # Create a copy with updated source_doc_id
                    new_img = EmbeddedImage(
                        image_path=img.image_path,
                        description=img.description,
                        source_doc_id=sub_doc_id,
                        page_num=img.page_num
                    )
                    sub_images.append(new_img)
            
            doc_type = classify_by_filename(filename)
            if doc_type is None:
                doc_type, confidence = classify_by_keywords(sub_text[:2000])

            splits[sub_id] = DocumentRecord(
                doc_id=sub_doc_id,
                doc_type=doc_type,
                file_path=pdf_path,
                raw_text=sub_text,
                page_count=(end - start + 1),
                extraction_status="success",
                has_tables=has_tables,
                images=sub_images,
            )

        return splits
