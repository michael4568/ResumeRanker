import docx
import sys

try:
    doc = docx.Document(sys.argv[1])
    for para in doc.paragraphs:
        if para.text.strip():
            print(para.text)
except Exception as e:
    print(f"Error: {e}")
