"""PDF text extraction helpers shared by the Streamlit app and CLI tools."""

from io import BytesIO
from pathlib import Path

from pypdf import PdfReader


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCUMENTS_DIR = PROJECT_ROOT / "data" / "documents"


def load_pdf_pages(pdf_source, source_name=None):
    """Extract text pages from a PDF path or in-memory PDF bytes.

    Each returned page contains its source filename and 1-based page number.
    Scanned/image-only pages are skipped because this project does not use OCR.
    """
    if isinstance(pdf_source, (bytes, bytearray)):
        reader = PdfReader(BytesIO(pdf_source))
        filename = source_name or "uploaded.pdf"
    else:
        pdf_path = Path(pdf_source)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        if pdf_path.suffix.lower() != ".pdf":
            raise ValueError("Only PDF files are supported.")
        reader = PdfReader(str(pdf_path))
        filename = source_name or pdf_path.name

    if reader.is_encrypted:
        raise ValueError("Password-protected PDFs are not supported.")

    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        pages.append({
            "text": text,
            "metadata": {
                "source": filename,
                "page": page_number,
            },
        })
    return pages


def load_uploaded_pdf(pdf_bytes, source_name):
    """Extract pages from a Streamlit-uploaded PDF byte string."""
    if not isinstance(pdf_bytes, (bytes, bytearray)):
        raise TypeError("Uploaded PDF content must be bytes.")
    return load_pdf_pages(bytes(pdf_bytes), source_name=source_name)


def load_pdf(pdf_path):
    """Load one PDF from disk."""
    return load_pdf_pages(pdf_path)


def load_documents(documents_dir=DOCUMENTS_DIR):
    """Load every PDF in data/documents and return extracted pages."""
    documents_dir = Path(documents_dir)
    if not documents_dir.exists():
        raise FileNotFoundError(
            f"Document folder not found: {documents_dir}. Create it and add PDFs."
        )

    pdf_files = sorted(documents_dir.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDF files found in: {documents_dir}")
        return []

    all_pages = []
    for pdf_file in pdf_files:
        try:
            pages = load_pdf(pdf_file)
            all_pages.extend(pages)
            print(f"{pdf_file.name}: extracted {len(pages)} text page(s).")
        except Exception as exc:
            print(f"Skipped {pdf_file.name}: {exc}")

    return all_pages


if __name__ == "__main__":
    pages = load_documents()
    print(f"\nTotal extracted pages: {len(pages)}")
