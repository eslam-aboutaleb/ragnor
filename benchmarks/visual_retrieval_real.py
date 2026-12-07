# ruff: noqa: PLC0415
"""Real visual-model page retrieval benchmark (ragnor issue #68, AC4 evidence).

Same machinery as benchmarks/visual_retrieval (VisualIndexer, InMemoryVisualIndex,
VisualRetriever, fusion) but with a REAL embedding model (CLIP ViT-B/32, local,
free) over 48 real scanned/visual pages from Wikimedia Commons in four visually
distinct categories. Relevance ground truth = Commons category membership.
Text-only baseline: these are raster images with no text layer, so text recall
is zero by construction (same construction as the fake-embedder benchmark).
"""

from __future__ import annotations

import io
import json
import statistics
import time
from pathlib import Path

from ragnor.retrieval.visual import (
    InMemoryVisualIndex,
    ScoreCalibrator,
    VisualIndexer,
    VisualModel,
    VisualPage,
    VisualRetriever,
    SourceReference,
    fuse_results,
)
import hashlib  # noqa: E402

import os  # noqa: E402

ROOT = Path(os.environ.get("VISUAL_REAL_ROOT", "/tmp/vis68"))  # noqa: S108 - local corpus cache
CATS = ["map", "drawing", "botanical", "sheet"]
QUERIES = {
    "map": [
        "an old scanned map",
        "a vintage cartographic map with borders",
        "a historical atlas map page",
    ],
    "drawing": [
        "a technical engineering drawing",
        "a schematic blueprint sketch",
        "a mechanical patent-style diagram",
    ],
    "botanical": [
        "a botanical illustration of a plant",
        "a vintage scientific plant engraving",
        "a hand-colored botanical plate",
    ],
    "sheet": [
        "a vintage sheet music cover",
        "an old music score title page",
        "an illustrated sheet music front page",
    ],
}
NEGATIVES = [
    "a portrait photograph of a farmer",
    "a handwritten letter page",
    "an aerial photograph of a city skyline",
]


class ClipProvider:
    remote = False

    def __init__(self):
        import torch  # noqa: PLC0415 - optional heavy dep, lazy by design
        from transformers import CLIPModel, CLIPProcessor  # noqa: PLC0415

        name = "openai/clip-vit-base-patch32"
        self._torch = torch
        self._m = CLIPModel.from_pretrained(name)
        self._p = CLIPProcessor.from_pretrained(name)
        from huggingface_hub import HfApi  # noqa: PLC0415

        rev = HfApi().model_info(name).sha or "unknown"
        self.model = VisualModel(name, rev[:12], int(self._m.config.projection_dim))
        self._m.eval()

    def _norm_rows(self, feats):
        if hasattr(feats, "pooler_output"):
            feats = feats.pooler_output
        t = self._torch.as_tensor(feats, dtype=self._torch.float32)
        t = t / t.norm(dim=-1, keepdim=True)
        return [row.tolist() for row in t]

    def embed_pages(self, images):
        from PIL import Image  # noqa: PLC0415

        ims = [Image.open(io.BytesIO(b)).convert("RGB") for b in images]
        with self._torch.no_grad():
            inputs = self._p(images=ims, return_tensors="pt")
            feats = self._m.get_image_features(**inputs)
        return [[v] for v in self._norm_rows(feats)]  # one vector per page

    def embed_query(self, text):
        with self._torch.no_grad():
            inputs = self._p(text=[text], return_tensors="pt")
            feats = self._m.get_text_features(**inputs)
        return [self._norm_rows(feats)[0]]


def percentile(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def main():
    provider = ClipProvider()
    index = InMemoryVisualIndex(provider.model)
    pages = []
    for cat in CATS:
        for f in sorted(ROOT.glob(f"{cat}_*.jpg")):
            data = f.read_bytes()
            from PIL import Image  # noqa: PLC0415

            w, h = Image.open(io.BytesIO(data)).size
            pid = f"{cat}-{f.stem}"
            pages.append(
                (
                    VisualPage(
                        tenant="bench68",
                        page_id=pid,
                        source=SourceReference("commons", f.stem, "v1"),
                        page=1,
                        artifact_ref=f"private://bench68/{pid}",
                        width=w,
                        height=h,
                        content_sha256=hashlib.sha256(data).hexdigest(),
                        classification="needs_review",
                        reason=f"visual-only {cat} scan",
                    ),
                    data,
                    cat,
                )
            )
    t0 = time.perf_counter()
    batch = [(p, d) for p, d, _ in pages]
    report = VisualIndexer(provider, index).index("bench68", batch)
    index_seconds = time.perf_counter() - t0
    retriever = VisualRetriever(
        provider, index, type("Allow", (), {"is_authorized": lambda s, *a: True})()
    )

    k = 5
    cat_of = {p.page_id: c for p, _, c in pages}
    recalls, rrs, precs, lats, pos_hit_scores = [], [], [], [], []
    nq = 0
    for cat in CATS:
        for q in QUERIES[cat]:
            nq += 1
            t = time.perf_counter()
            hits = retriever.search("bench68", "u", q, limit=k)
            lats.append((time.perf_counter() - t) * 1000)
            ranked = [h.page_id for h in hits]
            rel = [pid for pid in ranked if cat_of[pid] == cat]
            recalls.append(1.0 if rel else 0.0)
            precs.append(len(rel) / k)
            rrs.append(1 / (ranked.index(rel[0]) + 1) if rel else 0.0)
            if hits:
                pos_hit_scores.append(hits[0].score)
    neg_scores = []
    for q in NEGATIVES:
        hits = retriever.search("bench68", "u", q, limit=1)
        neg_scores.append(hits[0].score if hits else 0.0)

    # fused with an empty text channel, mirroring the synthetic benchmark
    cal = ScoreCalibrator(
        [
            h.score
            for h in index.search(
                "bench68", provider.embed_query(QUERIES["map"][0]), provider.model, len(pages)
            )
        ]
    )
    fused_recalls = []
    for cat in CATS:
        for q in QUERIES[cat]:
            ev = retriever.search("bench68", "u", q, limit=k)
            ranked = [
                r.evidence.page_id
                for r in fuse_results(ev, [], visual_calibrator=cal, text_calibrator=cal, limit=k)
                if r.evidence
            ]
            fused_recalls.append(1.0 if any(cat_of[p] == cat for p in ranked) else 0.0)

    result = {
        "benchmark": "visual-page-retrieval-real",
        "provider": f"{provider.model.model_id}@{provider.model.revision}",
        "provider_is_fake": False,
        "provider_kind": "CLIP ViT-B/32 single-vector (not ColPali multi-vector)",
        "pages": len(pages),
        "categories": {c: sum(1 for p, _, cc in pages if cc == c) for c in CATS},
        "corpus": (
            "48 real scans/prints from Wikimedia Commons categories: "
            + "maps, technical drawings, botanical illustrations, sheet music covers"
        ),
        "queries": nq,
        "k": k,
        "text_only": {
            "recall_at_5": 0.0,
            "note": "raster images, no text layer; lexical baseline empty by construction",
        },
        "visual": {
            "recall_at_5": statistics.fmean(recalls),
            "precision_at_5": statistics.fmean(precs),
            "mrr": statistics.fmean(rrs),
            "latency_ms_p50": percentile(lats, 0.5),
            "latency_ms_p95": percentile(lats, 0.95),
        },
        "fused_recall_at_5": statistics.fmean(fused_recalls),
        "index_seconds": index_seconds,
        "patches_total": report.patches,
        "index_memory_bytes_estimate": report.patches * provider.model.dim * 4,
        "negative_queries": len(NEGATIVES),
        "negative_top_score_max": max(neg_scores),
        "positive_top_score_min": min(pos_hit_scores),
        "score_separation_margin": min(pos_hit_scores) - max(neg_scores),
        "notes": [
            "Ground truth is Wikimedia Commons category membership of each downloaded file.",
            (
                "Single-vector CLIP stands in for a ColPali-style multi-vector "
                + "model: it exercises the same host ports and index, but does not "
                + "measure multi-vector patch quality."
            ),
            "All embedding is local and free; no API calls, no cost.",
        ],
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
