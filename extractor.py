import os
import re

def extract_text(filepath):
    ext = os.path.splitext(filepath)[1].lower()
    
    if ext == ".txt":
        return _extract_txt(filepath)
    elif ext == ".pdf":
        return _extract_pdf(filepath)
    elif ext in (".html", ".htm"):
        return _extract_html(filepath)
    elif ext in (".png", ".jpg", ".jpeg"):
        return _extract_image(filepath)
    else:
        # Try reading as plain text, fail gracefully
        try:
            return _extract_txt(filepath)
        except:
            print(f"Warning: unsupported format {ext}, skipping {filepath}")
            return ""

def _extract_txt(filepath):
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def _extract_pdf(filepath):
    try:
        from pypdf import PdfReader
        reader = PdfReader(filepath)
        pages = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                pages.append(text)
        return "\n\n".join(pages)
    except ImportError:
        print("pypdf not installed. Run: pip install pypdf")
        return ""

def _extract_html(filepath):
    try:
        from bs4 import BeautifulSoup
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            soup = BeautifulSoup(f.read(), "html.parser")
        # Remove script and style tags
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        return soup.get_text(separator="\n")
    except ImportError:
        print("beautifulsoup4 not installed. Run: pip install beautifulsoup4")
        return ""

def _extract_image(filepath):
    try:
        import pytesseract
        from PIL import Image
        img = Image.open(filepath)
        return pytesseract.image_to_string(img)
    except ImportError:
        print("pytesseract/Pillow not installed. Run: pip install pytesseract Pillow")
        print("Also needs Tesseract binary: https://tesseract-ocr.github.io/tessdoc/Installation.html")
        return ""