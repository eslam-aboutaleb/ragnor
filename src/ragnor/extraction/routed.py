"""Routed per-page extraction: profile, plan, execute, aggregate (zero deps).

This wires the deterministic router (:mod:`ragnor.extraction.routing`) into
extraction. A host registers a page profiler and page-level providers keyed
by capability. :class:`RoutedExtractor` profiles the document, plans one
:class:`RouteDecision` per page, then executes the cheapest usable provider
with bounded concurrency and a per-page timeout, falling back through the
page's preference order when a provider fails, times out or returns
nothing. Pages are aggregated into a single :class:`ExtractionResult`.

Nothing is silently dropped: a verified blank page is recorded ``BLANK``; a
page no provider can read is recorded ``FAILED`` with typed, content-free
attempts; and the document status reflects any failure. Error messages and
attempts never carry provider exception text or document content.
"""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ragnor.extraction.errors import ExtractionConfigError, ExtractionError
from ragnor.extraction.fingerprint import fingerprint_hash, safe_provider_options
from ragnor.extraction.registry import Capability
from ragnor.extraction.routing import (
    Available,
    PageProfile,
    Route,
    RouteOptions,
    plan_document,
    preferences_for,
)
from ragnor.extraction.serializers import region_text
from ragnor.extraction.types import (
    SCHEMA_VERSION,
    AttemptStatus,
    DocumentProfile,
    ExtractionAttempt,
    ExtractionResult,
    ExtractionStatus,
    Page,
    PageStatus,
    ReasonCode,
    Region,
    RegionKind,
)

#: Letter page, used when the profiler could not read the frame.
_DEFAULT_FRAME = (612.0, 792.0)

#: Async page handler: (document bytes, page number, page profile) -> regions
#: or plain text. ``None`` and empty output mean the provider read nothing.
PageHandler = Callable[[bytes, int, PageProfile], Awaitable[Sequence[Region] | str | None]]

#: Sync profiler: document bytes -> one PageProfile per page, in page order.
ProfilerFn = Callable[[bytes], list[PageProfile]]


@dataclass(frozen=True)
class RoutedProvider:
    """A page-level provider the router can pick for one capability."""

    provider_id: str
    version: str
    capability: Capability
    handler: PageHandler
    remote: bool = False
    provider_options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.provider_id, str) or not self.provider_id:
            raise ExtractionConfigError("invalid_provider")
        if not isinstance(self.version, str) or not self.version:
            raise ExtractionConfigError("invalid_provider")
        object.__setattr__(self, "capability", Capability(self.capability))

    @classmethod
    def from_object(
        cls,
        capability: Capability,
        provider: Any,
        *,
        provider_id: str | None = None,
        remote: bool = False,
    ) -> RoutedProvider:
        """Wrap an object exposing an async ``extract_page(data, page, *, profile)``."""
        extract_page = getattr(provider, "extract_page", None)
        if not callable(extract_page):
            raise ExtractionConfigError("invalid_provider")

        async def handler(data: bytes, page: int, profile: PageProfile):
            return await extract_page(data, page, profile=profile)

        return cls(
            provider_id or str(getattr(provider, "id", type(provider).__name__)),
            str(getattr(provider, "version", "0")),
            capability,
            handler,
            remote=remote,
            provider_options=safe_provider_options(getattr(provider, "options", {})),
        )

    def fingerprint(self) -> dict[str, Any]:
        return {
            "id": self.provider_id,
            "version": self.version,
            "capability": self.capability.value,
            "remote": self.remote,
            "options": safe_provider_options(self.provider_options),
        }


class RoutedExtractor:
    """Per-page extractor over the deterministic router.

    ``options`` feeds ``ingestion.versioning.build_snapshot``: changing a
    provider id, version, option, the routing policy or the execution bounds
    changes the fingerprint; an unchanged configuration compares equal.
    """

    id = "routed"
    version = "1"

    def __init__(  # noqa: PLR0913 -- explicit host configuration
        self,
        profiler: ProfilerFn,
        providers: Iterable[RoutedProvider],
        *,
        policy: RouteOptions | None = None,
        page_concurrency: int = 4,
        page_timeout: float = 30.0,
        accept_partial: bool = False,
    ) -> None:
        providers = tuple(providers)
        if not callable(profiler):
            raise ExtractionConfigError("invalid_provider")
        if not providers:
            raise ExtractionConfigError("no_provider")
        ids = [p.provider_id for p in providers]
        if len(set(ids)) != len(ids):
            raise ExtractionConfigError("duplicate_provider")
        if type(page_concurrency) is not int or page_concurrency < 1:
            raise ExtractionConfigError("invalid_options")
        if not isinstance(page_timeout, (int, float)) or not page_timeout > 0:
            raise ExtractionConfigError("invalid_options")
        self._profiler = profiler
        self._providers = providers
        self._policy = policy or RouteOptions()
        self._page_concurrency = page_concurrency
        self._page_timeout = float(page_timeout)
        self._accept_partial = accept_partial

    @property
    def options(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "accept_partial": self._accept_partial,
            "policy": safe_provider_options(vars(self._policy)),
            "providers": sorted((p.fingerprint() for p in self._providers), key=lambda f: f["id"]),
            "extractor_options": {
                "page_concurrency": self._page_concurrency,
                "page_timeout": self._page_timeout,
            },
        }

    @property
    def fingerprint(self) -> str:
        """Stable hash of :attr:`options`, for snapshot comparisons."""
        return fingerprint_hash(self.options)

    def _available(self) -> Available:
        local: set[Capability] = set()
        remote: set[Capability] = set()
        for p in self._providers:
            (remote if p.remote else local).add(p.capability)
        return Available(frozenset(local), frozenset(remote - local))

    async def aextract_result(
        self, data: bytes, *, name: str = "", media_type: str = "", revision: str | None = None
    ) -> ExtractionResult:
        revision = revision or hashlib.sha256(data).hexdigest()
        try:
            profiles = await asyncio.to_thread(self._profiler, data)
        except Exception as exc:  # profiler messages may carry content; sanitize
            raise ExtractionError("invalid_document") from exc
        if not profiles:
            raise ExtractionError("invalid_document")

        decisions = plan_document(profiles, self._available(), self._policy)
        semaphore = asyncio.Semaphore(self._page_concurrency)
        attempts: list[ExtractionAttempt] = []

        async def run_page(
            profile: PageProfile, route: Route, capability: Capability | None
        ) -> Page:
            async with semaphore:
                return await self._extract_page(data, profile, route, capability, attempts)

        try:
            pages = await asyncio.gather(
                *(
                    run_page(p, d.route, d.capability)
                    for p, d in zip(profiles, decisions, strict=True)
                )
            )
        except asyncio.CancelledError as exc:
            raise ExtractionError("cancelled", attempts=attempts) from exc

        failed = any(p.status is PageStatus.FAILED for p in pages)
        if failed and not self._accept_partial:
            raise ExtractionError("partial_only", attempts=attempts)
        status = ExtractionStatus.PARTIAL if failed else ExtractionStatus.COMPLETE
        reason = ReasonCode.PARTIAL_OUTPUT if failed else None
        profile_doc = DocumentProfile(
            media_type=media_type or "application/pdf",
            page_count=len(pages),
            has_text_layer=any(p.char_count > 0 for p in profiles),
            has_images=any(p.has_images for p in profiles),
            size_bytes=len(data),
            source_sha256=revision if len(revision) == 64 else None,
        )
        try:
            return ExtractionResult(
                revision,
                tuple(pages),
                profile_doc,
                status,
                reason,
                tuple(attempts),
            )
        except ValueError as exc:
            raise ExtractionError("invalid_output", attempts=attempts) from exc

    def extract_result(
        self, data: bytes, *, name: str = "", media_type: str = ""
    ) -> ExtractionResult:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.aextract_result(data, name=name, media_type=media_type))
        raise ExtractionConfigError("invalid_mode")  # use aextract_result inside a running loop

    def extract_pages(self, data: bytes, *, name: str = "") -> list[tuple[int, str]]:
        result = self.extract_result(data, name=name)
        return [
            (
                page.number,
                "\n\n".join(t for r in page.ordered_regions() if (t := region_text(r))),
            )
            for page in sorted(result.pages, key=lambda p: p.number)
        ]

    def extract(self, data: bytes, *, name: str = "") -> str:
        return "\n\n".join(text for _, text in self.extract_pages(data, name=name) if text)

    async def _extract_page(
        self,
        data: bytes,
        profile: PageProfile,
        route: Route,
        capability: Capability | None,
        attempts: list[ExtractionAttempt],
    ) -> Page:
        if route is Route.SKIP_BLANK:
            return self._page_shell(profile, PageStatus.BLANK)
        if route is Route.UNROUTABLE:
            # Recorded, not dropped: the missing capability is visible here.
            return self._page_shell(profile, PageStatus.FAILED)

        for _, cap in preferences_for(profile, self._policy):
            candidates = [p for p in self._providers if p.capability is cap and self._usable(p)]
            for provider in candidates:
                page = await self._try_provider(data, profile, provider, attempts)
                if page is not None:
                    return page
        # Every usable provider failed: typed attempts explain why.
        return self._page_shell(profile, PageStatus.FAILED)

    def _usable(self, provider: RoutedProvider) -> bool:
        return not provider.remote or self._policy.allow_remote

    async def _try_provider(
        self,
        data: bytes,
        profile: PageProfile,
        provider: RoutedProvider,
        attempts: list[ExtractionAttempt],
    ) -> Page | None:
        options_fp = fingerprint_hash(provider.fingerprint()["options"])
        try:
            output = await asyncio.wait_for(
                provider.handler(data, profile.page, profile), timeout=self._page_timeout
            )
        except TimeoutError:
            attempts.append(
                ExtractionAttempt(
                    provider.provider_id,
                    provider.version,
                    AttemptStatus.TIMED_OUT,
                    ReasonCode.TIMEOUT,
                    options_fp,
                )
            )
            return None
        except asyncio.CancelledError:
            attempts.append(
                ExtractionAttempt(
                    provider.provider_id,
                    provider.version,
                    AttemptStatus.CANCELLED,
                    options_fingerprint=options_fp,
                )
            )
            raise
        except Exception:
            attempts.append(
                ExtractionAttempt(
                    provider.provider_id,
                    provider.version,
                    AttemptStatus.FAILED,
                    ReasonCode.PROVIDER_ERROR,
                    options_fp,
                )
            )
            return None

        try:
            page = self._build_page(profile, provider, output)
        except (ValueError, TypeError):
            page = None
        if page is None:
            attempts.append(
                ExtractionAttempt(
                    provider.provider_id,
                    provider.version,
                    AttemptStatus.FAILED,
                    ReasonCode.INVALID_OUTPUT,
                    options_fp,
                )
            )
            return None
        attempts.append(
            ExtractionAttempt(
                provider.provider_id,
                provider.version,
                AttemptStatus.SUCCEEDED,
                options_fingerprint=options_fp,
                pages=1,
            )
        )
        return page

    def _build_page(
        self, profile: PageProfile, provider: RoutedProvider, output: Sequence[Region] | str | None
    ) -> Page | None:
        width, height = self._frame(profile)
        if output is None:
            return None
        if isinstance(output, str):
            if not output.strip():
                return None
            page = Page(profile.page, width, height, rotation=profile.rotation)
            region = Region(
                f"p{profile.page}r1",
                RegionKind.TEXT,
                profile.page,
                page.box(0.0, 0.0, width, height),
                0,
                text=output,
                method=provider.provider_id,
            )
            return Page(profile.page, width, height, (region,), rotation=profile.rotation)
        regions = tuple(output)
        if not regions:
            return None
        return Page(profile.page, width, height, regions, rotation=profile.rotation)

    @staticmethod
    def _frame(profile: PageProfile) -> tuple[float, float]:
        if profile.width > 0 and profile.height > 0:
            return profile.width, profile.height
        return _DEFAULT_FRAME

    def _page_shell(self, profile: PageProfile, status: PageStatus) -> Page:
        width, height = self._frame(profile)
        return Page(profile.page, width, height, rotation=profile.rotation, status=status)


__all__ = [
    "PageHandler",
    "ProfilerFn",
    "RoutedExtractor",
    "RoutedProvider",
]
