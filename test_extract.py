
from app.extract import extract_text_from_pdf

pdf_path = "Sound.pdf"

text = extract_text_from_pdf(pdf_path)

print(text[:1000])
