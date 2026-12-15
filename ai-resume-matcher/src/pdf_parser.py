"""
In-memory PDF extraction and validation module.
Processes uploaded files without persisting sensitive candidate data to disk.
"""

import io
from pypdf import PdfReader
from pypdf.errors import PdfReadError

MAX_FILE_SIZE_MB = 5


class PDFExtractionError(Exception):
    """Custom exception for invalid, empty, or unreadable PDF resumes."""


def extract_text_from_pdf(uploaded_file) -> str:
    """
    Extract plain text from an uploaded PDF file buffer in memory.
    """
    if uploaded_file is None:
        raise PDFExtractionError("No PDF file was uploaded.")

    file_size_mb = uploaded_file.size / (1024 * 1024)
    if file_size_mb > MAX_FILE_SIZE_MB:
        raise PDFExtractionError(
            f"File size ({file_size_mb:.1f} MB) exceeds the {MAX_FILE_SIZE_MB} MB limit."
        )

    try:
        pdf_bytes = io.BytesIO(uploaded_file.getvalue())
        reader = PdfReader(pdf_bytes)

        if reader.is_encrypted:
            raise PDFExtractionError(
                "The uploaded PDF is password-protected. Please upload an unlocked PDF."
            )

        extracted_pages: list[str] = []
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                extracted_pages.append(page_text)

        full_text = "\n".join(extracted_pages).strip()

        if len(full_text) < 50:
            raise PDFExtractionError(
                "Could not extract readable text from this PDF. "
                "It may be a scanned image. Please upload a text-based PDF."
            )

        return full_text

    except PDFExtractionError:
        raise
    except PdfReadError as exc:
        raise PDFExtractionError("Corrupted or invalid PDF file format.") from exc
    except Exception as exc:
        raise PDFExtractionError(f"Unexpected error reading PDF: {exc}") from exc
