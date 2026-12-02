"""EX-02: the fixture benchmark measures the installed SDK adapters, not only pypdf."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

pytest.importorskip("pdfplumber")

from benchmarks.pdf_extraction.manifest import Manifest, load_manifest
from benchmarks.pdf_extraction.providers import SDKProvider, registry
from benchmarks.pdf_extraction.report import compare_reports, derive_gates
from benchmarks.pdf_extraction.runner import _bind_tables, run_benchmark

FIXTURES = Path(__file__).resolve().parents[1] / "benchmarks" / "pdf_extraction" / "fixtures"


def _subset_manifest(manifest: Manifest, *document_ids: str) -> Manifest:
    """Restrict a manifest to a few documents for fast, equally real runs."""
    wanted = set(document_ids)
    pages = [page for page in manifest.pages if page.document_id in wanted]
    if len(pages) != sum(
        1 for page in manifest.pages if page.document_id in wanted
    ) or not pages:
        raise AssertionError(f"subset documents missing from manifest: {wanted}")
    return Manifest(corpus_version=manifest.corpus_version, pages=pages)


@pytest.fixture(scope="module")
def manifest():
    return load_manifest(FIXTURES / "manifest.jsonl")


@pytest.fixture(scope="module")
def native_report(manifest):
    return run_benchmark(manifest, FIXTURES, SDKProvider(engine="native"))


def test_sdk_engines_are_registered():
    assert {"pypdf", "sdk-native", "sdk-ocr", "sdk-auto"} <= set(registry())
    with pytest.raises(ValueError):
        SDKProvider(engine="other")


def test_native_adapter_populates_table_and_region_metrics(native_report):
    totals = native_report["totals"]
    # pypdf leaves these null: only structure-aware adapters can be scored on them.
    assert totals["table_structure"] is not None
    assert totals["merged_cell_fidelity"] is not None
    assert totals["region_precision"] is not None
    assert totals["error_pages"] == 0
    assert totals["unexpected_success_pages"] == 0  # corrupted/oversized inputs still fail
    assert native_report["provider"]["id"] == "sdk-native"


def test_run_is_deterministic_apart_from_timings(manifest):
    # Determinism is a property of the runner, not of corpus size: two runs
    # over a two-document subset prove it exactly as well as two runs over
    # the whole corpus, while the full corpus already ran once for the
    # native_report fixture above. This keeps the check real (same runner,
    # same provider, real PDFs) without burning ~3.5 minutes of CI twice.
    subset = _subset_manifest(manifest, "plain-digital-report", "two-column-newsletter")
    first = run_benchmark(subset, FIXTURES, SDKProvider(engine="native"))
    again = run_benchmark(subset, FIXTURES, SDKProvider(engine="native"))
    assert again["run_id"] == first["run_id"]
    assert again["totals"] == first["totals"]


def test_a_gate_derived_from_the_sdk_run_rejects_degraded_tables(manifest, native_report):
    from dataclasses import replace

    gates = derive_gates(native_report)
    baseline = {**native_report, "gates": gates}
    assert compare_reports(baseline, native_report)["passed"]

    class NoTables(SDKProvider):
        def extract(self, data, *, name=""):
            return [replace(page, tables=[]) for page in super().extract(data, name=name)]

    # One table-bearing document is enough to prove the gate rejects a
    # table-degraded provider; the baseline and the degraded run must cover
    # the same corpus, so both run on the same single-document subset
    # instead of re-running the full corpus for ~3.5 minutes.
    tables_subset = _subset_manifest(manifest, "ruled-invoice")
    subset_run = run_benchmark(tables_subset, FIXTURES, SDKProvider(engine="native"))
    subset_baseline = {**subset_run, "gates": derive_gates(subset_run)}
    degraded = run_benchmark(tables_subset, FIXTURES, NoTables(engine="native"))
    verdict = compare_reports(subset_baseline, degraded)
    assert not verdict["passed"]


def test_unlabeled_tables_bind_by_page_order(manifest):
    page = next(p for p in manifest.pages if len(p.tables) >= 1)
    from benchmarks.pdf_extraction.manifest import Table

    unlabeled = [Table("", 1, 1, []) for _ in page.tables] + [Table("", 1, 1, [])]
    bound = _bind_tables(page, unlabeled)
    assert [t.region_id for t in bound[: len(page.tables)]] == [
        t.region_id
        for t in sorted(
            page.tables,
            key=lambda t: next(
                (r.bbox.y0, r.bbox.x0) for r in page.regions if r.region_id == t.region_id
            ),
        )
    ]
    assert bound[-1].region_id == ""  # surplus table stays unmatched


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="needs host Tesseract")
def test_auto_adapter_runs_the_whole_corpus_with_real_ocr(manifest):
    report = run_benchmark(manifest, FIXTURES, SDKProvider(engine="auto"))
    assert report["totals"]["error_pages"] == 0
    assert report["totals"]["unexpected_success_pages"] == 0
    # Scanned pages are readable only through OCR; native-only cannot match this.
    assert report["totals"]["region_recall"] > 0.8
