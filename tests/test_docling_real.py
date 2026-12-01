"""Real Docling conversion against generated PDFs.

Skipped unless the ``pdf-docling`` extra is installed. The adapter never
downloads models implicitly, so CI provisions them first
(``docling-tools models download``) and points ``RAGNOR_DOCLING_ARTIFACTS``
at the directory; locally, run the same two steps before this file.
"""

from __future__ import annotations

import os

import pytest

pytest.importorskip("docling")

from ragnor.ingestion import DoclingPDFExtractor, PageExtractionStatus
from ragnor.ingestion.extraction_types import PDFExtractionLimits
from tests.pdf_fixtures import digital_pdf, mixed_pdf


def _extractor() -> DoclingPDFExtractor:
    artifacts = os.environ.get("RAGNOR_DOCLING_ARTIFACTS") or None
    return DoclingPDFExtractor(
        artifacts_path=artifacts,
        do_ocr=False,
        policy="allow_partial",
        limits=PDFExtractionLimits(
            timeout_seconds=int(os.environ.get("RAGNOR_DOCLING_TIMEOUT", "600"))
        ),
    )


def test_real_docling_extracts_native_text_from_digital_pdf():
    outcomes = _extractor().extract_outcomes(digital_pdf())
    assert len(outcomes) == 1
    page = outcomes[0]
    # Docling content is real but unverified: PARTIAL until a host verifies.
    assert page.status is PageExtractionStatus.PARTIAL
    assert page.reason == "docling_verification_required"
    assert "Native SDK text" in page.text
    assert page.provider == "docling"


def test_real_docling_mixed_pdf_extracts_text_page_and_records_scan():
    outcomes = _extractor().extract_outcomes(mixed_pdf())
    assert len(outcomes) == 2
    first, second = outcomes
    assert first.status is PageExtractionStatus.PARTIAL
    assert "Native SDK text" in first.text
    # The scanned page is recorded, never dropped or certified empty: with
    # OCR off it keeps its baseline status and carries no invented text.
    assert second.status is PageExtractionStatus.NEEDS_OCR
    assert not second.text.strip()
