"""Docling as a benchmark provider (issue #62 / EX-04).

Registered lazily so the benchmark never imports Docling unless this
provider is selected. Models must be provisioned ahead of time (the adapter
never downloads implicitly); point ``RAGNOR_DOCLING_ARTIFACTS`` at the
directory produced by ``docling-tools models download``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

from benchmarks.pdf_extraction.providers import ProviderPage


@dataclass
class DoclingBenchProvider:
    """The real ``DoclingPDFExtractor`` adapter over the benchmark corpus."""

    max_pages: int = 1000
    do_ocr: bool = False
    id: str = "docling"
    version: str = "1"
    config: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.config = {
            "max_pages": self.max_pages,
            "do_ocr": self.do_ocr,
            "artifacts_path": bool(os.environ.get("RAGNOR_DOCLING_ARTIFACTS")),
        }

    def library_versions(self) -> dict[str, str]:
        try:
            import docling  # noqa: PLC0415
        except ImportError:
            return {"docling": "not-installed"}
        return {"docling": getattr(docling, "__version__", "unknown")}

    def extract(self, data: bytes, *, name: str = "") -> list[ProviderPage]:
        from ragnor.ingestion import DoclingPDFExtractor, PageExtractionStatus  # noqa: PLC0415
        from ragnor.ingestion.extraction_types import PDFExtractionLimits  # noqa: PLC0415

        extractor = DoclingPDFExtractor(
            artifacts_path=os.environ.get("RAGNOR_DOCLING_ARTIFACTS") or None,
            do_ocr=self.do_ocr,
            policy="allow_partial",
            limits=PDFExtractionLimits(max_pages=self.max_pages, timeout_seconds=600),
        )
        pages: list[ProviderPage] = []
        for outcome in extractor.extract_outcomes(data):
            if outcome.status is PageExtractionStatus.FAILED:
                pages.append(ProviderPage(outcome.page, "", "error", error=outcome.reason or None))
                continue
            text = outcome.text or ""
            pages.append(
                ProviderPage(
                    page=outcome.page,
                    text=text,
                    status="ok" if text.strip() else "empty",
                )
            )
        return pages
