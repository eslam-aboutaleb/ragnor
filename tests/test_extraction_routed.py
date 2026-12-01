"""Routed extraction: router wired into per-page execution, nothing dropped.

Handlers are real async fakes (the host side of the seam); no ragnor
internals are mocked.
"""

from __future__ import annotations

import asyncio

import pytest

from ragnor.extraction import (
    AttemptStatus,
    Capability,
    ExtractionStatus,
    PageKind,
    PageProfile,
    PageStatus,
    ReasonCode,
    Region,
    RegionKind,
    RoutedExtractor,
    RoutedProvider,
    RouteOptions,
)
from ragnor.extraction.errors import ExtractionConfigError, ExtractionError

DATA = b"%PDF-fake"
FRAME = (612.0, 792.0)


def profile(page: int, kind: PageKind, **kw) -> PageProfile:
    return PageProfile(page, kind, width=FRAME[0], height=FRAME[1], **kw)


def digital(page: int) -> PageProfile:
    return profile(page, PageKind.DIGITAL, char_count=500)


def make_provider(cap, fn, *, pid=None, version="1", remote=False) -> RoutedProvider:
    return RoutedProvider(pid or f"{cap.value}-p", version, cap, fn, remote=remote)


def extractor(profiles, providers, **kw) -> RoutedExtractor:
    return RoutedExtractor(lambda data: list(profiles), providers, **kw)


class Calls:
    def __init__(self) -> None:
        self.seen: list[tuple[str, int]] = []
        self.concurrent = 0
        self.max_concurrent = 0

    def handler(self, pid: str, text: str = "text"):
        async def run(data: bytes, page: int, prof: PageProfile):
            self.concurrent += 1
            self.max_concurrent = max(self.max_concurrent, self.concurrent)
            try:
                await asyncio.sleep(0)
                self.seen.append((pid, page))
                return f"{text} {page}"
            finally:
                self.concurrent -= 1

        return run


def test_digital_document_uses_native_text_provider():
    calls = Calls()
    ext = extractor(
        [digital(1), digital(2)],
        [make_provider(Capability.TEXT, calls.handler("native"))],
    )
    result = ext.extract_result(DATA)
    assert result.status is ExtractionStatus.COMPLETE
    assert calls.seen == [("native", 1), ("native", 2)]
    assert all(p.status is PageStatus.EXTRACTED for p in result.pages)
    assert ext.extract(DATA) == "text 1\n\ntext 2"
    assert ext.extract_pages(DATA) == [(1, "text 1"), (2, "text 2")]
    succeeded = [a for a in result.attempts if a.status is AttemptStatus.SUCCEEDED]
    assert len(succeeded) == 2 and all(a.provider_id == "text-p" for a in succeeded)


def test_mixed_document_routes_each_page_to_its_capability():
    calls = Calls()
    ext = extractor(
        [digital(1), profile(2, PageKind.SCAN, has_images=True)],
        [
            make_provider(Capability.TEXT, calls.handler("native")),
            make_provider(Capability.OCR, calls.handler("ocr")),
        ],
    )
    result = ext.extract_result(DATA)
    assert result.status is ExtractionStatus.COMPLETE
    assert set(calls.seen) == {("native", 1), ("ocr", 2)}


def test_verified_blank_page_is_recorded_not_dropped_and_no_provider_called():
    calls = Calls()
    ext = extractor(
        [digital(1), profile(2, PageKind.BLANK)],
        [make_provider(Capability.TEXT, calls.handler("native"))],
    )
    result = ext.extract_result(DATA)
    assert calls.seen == [("native", 1)]
    assert result.page(2).status is PageStatus.BLANK
    assert result.status is ExtractionStatus.COMPLETE


def test_unroutable_page_is_failed_and_document_partial_when_accepted():
    ext = extractor(
        [digital(1), profile(2, PageKind.SCAN, has_images=True)],
        [make_provider(Capability.TEXT, lambda d, p, prof: asyncio.sleep(0, result="x"))],
        accept_partial=True,
    )
    result = ext.extract_result(DATA)
    assert result.page(2).status is PageStatus.FAILED
    assert result.status is ExtractionStatus.PARTIAL
    assert result.reason is ReasonCode.PARTIAL_OUTPUT


def test_unroutable_page_raises_partial_only_without_accept_partial():
    ext = extractor(
        [digital(1), profile(2, PageKind.SCAN, has_images=True)],
        [make_provider(Capability.TEXT, lambda d, p, prof: asyncio.sleep(0, result="x"))],
    )
    with pytest.raises(ExtractionError) as err:
        ext.extract_result(DATA)
    assert err.value.code == "partial_only"


def test_provider_failure_falls_back_through_preference_order():
    async def broken(data, page, prof):
        raise RuntimeError("boom with sensitive detail")

    ext = extractor(
        [profile(1, PageKind.MIXED, char_count=200, has_images=True)],
        [
            make_provider(Capability.LAYOUT, broken, pid="layout-p"),
            make_provider(Capability.OCR, lambda d, p, prof: asyncio.sleep(0, result="ocr ok")),
        ],
    )
    result = ext.extract_result(DATA)
    assert result.status is ExtractionStatus.COMPLETE
    assert "ocr ok" in ext.extract(DATA)
    failed = [a for a in result.attempts if a.status is AttemptStatus.FAILED]
    assert len(failed) == 1
    assert failed[0].provider_id == "layout-p"
    assert failed[0].reason is ReasonCode.PROVIDER_ERROR
    # No provider exception text survives anywhere in the serialized result.
    assert "sensitive" not in str(result.to_dict())


def test_provider_timeout_falls_back_with_timed_out_attempt():
    async def slow(data, page, prof):
        await asyncio.sleep(10)
        return "late"

    ext = extractor(
        [digital(1)],
        [
            make_provider(Capability.TEXT, slow, pid="slow-p"),
            make_provider(Capability.LAYOUT, lambda d, p, prof: asyncio.sleep(0, result="ok")),
        ],
        page_timeout=0.05,
    )
    result = ext.extract_result(DATA)
    assert result.status is ExtractionStatus.COMPLETE
    timed_out = [a for a in result.attempts if a.status is AttemptStatus.TIMED_OUT]
    assert len(timed_out) == 1 and timed_out[0].reason is ReasonCode.TIMEOUT


def test_provider_returning_invalid_regions_is_invalid_output_and_falls_back():
    async def bad_regions(data, page, prof):
        from ragnor.extraction import Page

        other = Page(page, 100.0, 100.0)  # wrong frame vs the profile
        return [Region("r1", RegionKind.TEXT, page, other.box(0, 0, 10, 10), 0, text="x")]

    ext = extractor(
        [digital(1)],
        [
            make_provider(Capability.TEXT, bad_regions, pid="bad-p"),
            make_provider(Capability.LAYOUT, lambda d, p, prof: asyncio.sleep(0, result="ok")),
        ],
    )
    result = ext.extract_result(DATA)
    assert result.status is ExtractionStatus.COMPLETE
    invalid = [a for a in result.attempts if a.reason is ReasonCode.INVALID_OUTPUT]
    assert len(invalid) == 1 and invalid[0].provider_id == "bad-p"


def test_provider_returning_empty_output_is_invalid_output_and_falls_back():
    calls = Calls()
    ext = extractor(
        [digital(1)],
        [
            make_provider(Capability.TEXT, lambda d, p, prof: asyncio.sleep(0, result="")),
            make_provider(Capability.LAYOUT, calls.handler("layout")),
        ],
    )
    result = ext.extract_result(DATA)
    assert result.status is ExtractionStatus.COMPLETE
    assert calls.seen == [("layout", 1)]
    invalid = [a for a in result.attempts if a.reason is ReasonCode.INVALID_OUTPUT]
    assert len(invalid) == 1 and invalid[0].provider_id == "text-p"


def test_all_providers_failed_marks_page_failed():
    async def broken(data, page, prof):
        raise RuntimeError("boom")

    ext = extractor(
        [digital(1)],
        [make_provider(Capability.TEXT, broken)],
        accept_partial=True,
    )
    result = ext.extract_result(DATA)
    assert result.page(1).status is PageStatus.FAILED
    assert result.status is ExtractionStatus.PARTIAL


async def test_cancellation_records_cancelled_attempt_and_raises_typed_error():
    started = asyncio.Event()

    async def slow(data, page, prof):
        started.set()
        await asyncio.sleep(60)
        return "late"

    ext = extractor([digital(1)], [make_provider(Capability.TEXT, slow)], page_timeout=60)
    task = asyncio.create_task(ext.aextract_result(DATA))
    await started.wait()
    task.cancel()
    with pytest.raises(ExtractionError) as err:
        await task
    assert err.value.code == "cancelled"
    assert any(a.status is AttemptStatus.CANCELLED for a in err.value.attempts)


def test_page_concurrency_is_bounded():
    calls = Calls()
    ext = extractor(
        [digital(i) for i in range(1, 9)],
        [make_provider(Capability.TEXT, calls.handler("native"))],
        page_concurrency=2,
    )
    ext.extract_result(DATA)
    assert calls.max_concurrent <= 2


def test_remote_provider_blocked_by_policy_until_allowed():
    scan = profile(1, PageKind.SCAN, has_images=True)
    remote_ocr = make_provider(
        Capability.OCR, lambda d, p, prof: asyncio.sleep(0, result="remote ok"), remote=True
    )
    blocked = extractor([scan], [remote_ocr], accept_partial=True)
    result = blocked.extract_result(DATA)
    assert result.page(1).status is PageStatus.FAILED

    allowed = extractor([scan], [remote_ocr], policy=RouteOptions(allow_remote=True))
    assert allowed.extract_result(DATA).status is ExtractionStatus.COMPLETE


def test_unknown_kind_prefers_ocr_then_layout():
    calls = Calls()
    ext = extractor(
        [profile(1, PageKind.UNKNOWN)],
        [
            make_provider(Capability.OCR, calls.handler("ocr")),
            make_provider(Capability.LAYOUT, calls.handler("layout")),
        ],
    )
    ext.extract_result(DATA)
    assert calls.seen == [("ocr", 1)]


def test_profiler_failure_is_sanitized_invalid_document():
    def broken_profiler(data):
        raise ValueError("/home/user/private/report.pdf is encrypted")

    ext = RoutedExtractor(
        broken_profiler, [make_provider(Capability.TEXT, Calls().handler("native"))]
    )
    with pytest.raises(ExtractionError) as err:
        ext.extract_result(DATA)
    assert err.value.code == "invalid_document"
    assert "private" not in str(err.value)


def test_empty_document_profile_list_is_invalid_document():
    ext = extractor([], [make_provider(Capability.TEXT, Calls().handler("native"))])
    with pytest.raises(ExtractionError) as err:
        ext.extract_result(DATA)
    assert err.value.code == "invalid_document"


def test_duplicate_region_ids_across_pages_is_invalid_output_not_crash():
    async def dup(data, page, prof):
        from ragnor.extraction import Page

        shell = Page(page, FRAME[0], FRAME[1])
        return [Region("same-id", RegionKind.TEXT, page, shell.box(0, 0, 10, 10), 0, text="x")]

    ext = extractor(
        [digital(1), digital(2)],
        [make_provider(Capability.TEXT, dup)],
    )
    with pytest.raises(ExtractionError) as err:
        ext.extract_result(DATA)
    assert err.value.code == "invalid_output"


def test_fingerprint_changes_with_policy_or_provider():
    def prov(pid, version="1"):
        return make_provider(Capability.TEXT, Calls().handler(pid), pid=pid, version=version)

    base = extractor([digital(1)], [prov("a")])
    assert base.fingerprint == extractor([digital(1)], [prov("a")]).fingerprint
    assert base.fingerprint != extractor([digital(1)], [prov("a", "2")]).fingerprint
    assert (
        base.fingerprint
        != extractor(
            [digital(1)], [prov("a")], policy=RouteOptions(prefer_layout_for_columns=False)
        ).fingerprint
    )
    assert base.fingerprint != extractor([digital(1)], [prov("a"), prov("b")]).fingerprint
    assert base.fingerprint != extractor([digital(1)], [prov("a")], page_timeout=5.0).fingerprint


def test_document_profile_aggregates_profiles():
    ext = extractor(
        [digital(1), profile(2, PageKind.SCAN, has_images=True)],
        [
            make_provider(Capability.TEXT, Calls().handler("native")),
            make_provider(Capability.OCR, Calls().handler("ocr")),
        ],
    )
    result = ext.extract_result(DATA)
    assert result.profile.page_count == 2
    assert result.profile.has_text_layer is True
    assert result.profile.has_images is True
    assert result.profile.size_bytes == len(DATA)


def test_result_round_trips_through_json():
    from ragnor.extraction import from_json, to_json

    ext = extractor([digital(1)], [make_provider(Capability.TEXT, Calls().handler("native"))])
    result = ext.extract_result(DATA)
    assert from_json(to_json(result)).to_dict() == result.to_dict()


def test_from_object_wraps_extract_page_objects():
    class FakeOCR:
        id = "fake-ocr"
        version = "3"
        options = {"lang": "eng"}

        async def extract_page(self, data, page, *, profile):
            return f"ocr {page}"

    ext = extractor(
        [profile(1, PageKind.SCAN, has_images=True)],
        [RoutedProvider.from_object(Capability.OCR, FakeOCR())],
    )
    result = ext.extract_result(DATA)
    assert result.status is ExtractionStatus.COMPLETE
    assert "ocr 1" in ext.extract(DATA)
    fp = ext.options["providers"][0]
    assert fp["id"] == "fake-ocr" and fp["options"] == {"lang": "eng"}


def test_from_object_rejects_objects_without_extract_page():
    with pytest.raises(ExtractionConfigError):
        RoutedProvider.from_object(Capability.OCR, object())


def test_config_validation():
    handler = Calls().handler("native")
    one = make_provider(Capability.TEXT, handler)
    with pytest.raises(ExtractionConfigError):
        RoutedExtractor(lambda d: [], [])
    with pytest.raises(ExtractionConfigError):
        RoutedExtractor(lambda d: [], [one, one])
    with pytest.raises(ExtractionConfigError):
        RoutedExtractor(lambda d: [], [one], page_concurrency=0)
    with pytest.raises(ExtractionConfigError):
        RoutedExtractor(lambda d: [], [one], page_timeout=0)
    with pytest.raises(ExtractionConfigError):
        RoutedExtractor("not-callable", [one])
    with pytest.raises(ExtractionConfigError):
        RoutedProvider("", "1", Capability.TEXT, handler)
    with pytest.raises(ExtractionConfigError):
        RoutedProvider("p", "", Capability.TEXT, handler)


def test_sync_extract_result_inside_running_loop_is_rejected():
    ext = extractor([digital(1)], [make_provider(Capability.TEXT, Calls().handler("native"))])

    async def run():
        with pytest.raises(ExtractionConfigError):
            ext.extract_result(DATA)

    asyncio.run(run())


def test_importing_routed_pulls_no_heavy_modules():
    import subprocess
    import sys

    code = (
        "import sys; import ragnor.extraction.routed;"
        "heavy = [m for m in sys.modules if m.split('.')[0] in"
        " {'docling','torch','transformers','litellm','pypdf'}];"
        "assert not heavy, heavy"
    )
    subprocess.run([sys.executable, "-c", code], check=True)  # noqa: S603 - trusted constants only
