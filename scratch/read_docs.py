import docx
import fitz  # PyMuPDF
from pathlib import Path

def extract_docx(file_path):
    print(f"\n--- EXTRACTING DOCX: {file_path} ---")
    doc = docx.Document(file_path)
    text = []
    for i, para in enumerate(doc.paragraphs):
        if para.text.strip():
            text.append(para.text.strip())
    # Also get tables
    for table in doc.tables:
        for row in table.rows:
            row_text = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_text:
                text.append(" | ".join(row_text))
    full_text = "\n".join(text)
    print(f"Extracted {len(full_text)} characters.")
    return full_text

def extract_pdf(file_path):
    print(f"\n--- EXTRACTING PDF: {file_path} ---")
    doc = fitz.open(file_path)
    text = []
    for page in doc:
        text.append(page.get_text())
    full_text = "\n".join(text)
    print(f"Extracted {len(full_text)} characters.")
    return full_text

def main():
    root = Path("c:/Users/rasha/OneDrive/Desktop/RedRobHack")
    
    docx_path = root / "Document from Rashad Alam.docx"
    if docx_path.exists():
        docx_text = extract_docx(docx_path)
        with open(root / "scratch/document_rashad_text.txt", "w", encoding="utf-8") as f:
            f.write(docx_text)
            
    pdf_path = root / "Executive Summary (2).pdf"
    if pdf_path.exists():
        pdf_text = extract_pdf(pdf_path)
        with open(root / "scratch/exec_summary_text.txt", "w", encoding="utf-8") as f:
            f.write(pdf_text)

if __name__ == "__main__":
    main()
