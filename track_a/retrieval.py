"""LaBSE passage retrieval with monotonic search and target-presence gating."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from track_a.forms import contains_target


@dataclass(frozen=True)
class RetrievalResult:
    kept: bool
    reason: str
    similarity: float
    method: str
    source_para_idx: int
    target_para_idx: int | None
    target_text: str | None
    matched_form: str | None


def sliding_windows(text: str, size: int = 70, step: int = 35) -> list[str]:
    toks = text.split()
    if len(toks) <= size:
        return [text]
    out: list[str] = []
    for start in range(0, len(toks) - size + 1, step):
        out.append(" ".join(toks[start : start + size]))
    if out and out[-1] != " ".join(toks[-size:]):
        out.append(" ".join(toks[-size:]))
    return out


class PassageRetriever:
    def __init__(
        self,
        model_name: str = "sentence-transformers/LaBSE",
        sim_threshold: float = 0.55,
        monotonic_radius: int = 4,
        sliding_window_tokens: int = 70,
        sliding_step: int = 35,
        distance_penalty: float = 0.02,
        device: str | None = None,
    ):
        self.model_name = model_name
        self.sim_threshold = sim_threshold
        self.monotonic_radius = monotonic_radius
        self.sliding_window_tokens = sliding_window_tokens
        self.sliding_step = sliding_step
        self.distance_penalty = distance_penalty
        self.device = device
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            kwargs = {}
            if self.device is not None:
                kwargs["device"] = self.device
            self._model = SentenceTransformer(self.model_name, **kwargs)
        return self._model

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 768), dtype=np.float32)
        return self.model.encode(
            list(texts),
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def retrieve_from_embeddings(
        self,
        source_emb: np.ndarray,
        source_para_idx: int,
        target_paragraphs: Sequence[str],
        target_forms: set[str],
        equal_counts: bool,
        para_embs: np.ndarray | None = None,
    ) -> RetrievalResult:
        """Like retrieve(), but accepts a precomputed source embedding and
        optional paragraph embeddings for the target document."""
        if not target_paragraphs:
            return RetrievalResult(
                kept=False,
                reason="empty_target_doc",
                similarity=0.0,
                method="none",
                source_para_idx=source_para_idx,
                target_para_idx=None,
                target_text=None,
                matched_form=None,
            )

        if para_embs is None:
            para_embs = self.encode(target_paragraphs)

        if equal_counts and source_para_idx < len(target_paragraphs):
            cand = target_paragraphs[source_para_idx]
            sim = float(source_emb @ para_embs[source_para_idx])
            ok, mf = contains_target(cand, target_forms)
            if sim >= self.sim_threshold and ok:
                return RetrievalResult(
                    kept=True,
                    reason="ok",
                    similarity=sim,
                    method="paragraph_1to1",
                    source_para_idx=source_para_idx,
                    target_para_idx=source_para_idx,
                    target_text=cand,
                    matched_form=mf,
                )
            if sim >= self.sim_threshold and not ok:
                # fall through to band search — target may be in a nearby para
                pass

        lo = max(0, source_para_idx - self.monotonic_radius)
        hi = min(len(target_paragraphs), source_para_idx + self.monotonic_radius + 1)
        band = list(range(lo, hi))

        # Score band paragraphs first (vectorized).
        band_sims = para_embs[band] @ source_emb
        candidates: list[tuple[float, int, str, str]] = []
        for local_i, j in enumerate(band):
            candidates.append(
                (float(band_sims[local_i]), j, target_paragraphs[j], "paragraph_labse")
            )

        if not equal_counts:
            # Sliding windows only inside the band (batched encode).
            win_meta: list[tuple[int, str]] = []
            win_texts: list[str] = []
            for j in band:
                for win in sliding_windows(
                    target_paragraphs[j],
                    self.sliding_window_tokens,
                    self.sliding_step,
                ):
                    win_meta.append((j, win))
                    win_texts.append(win)
            if win_texts:
                win_embs = self.encode(win_texts)
                win_sims = win_embs @ source_emb
                for (j, win), sim in zip(win_meta, win_sims):
                    candidates.append((float(sim), j, win, "sliding_labse"))

        best: RetrievalResult | None = None
        best_score = -1e9
        best_ungated: tuple[float, int, str, str] | None = None

        for sim, para_idx, text, method in candidates:
            dist = abs(para_idx - source_para_idx)
            score = sim - self.distance_penalty * dist
            if best_ungated is None or score > best_ungated[0]:
                best_ungated = (score, para_idx, text, method)
            ok, mf = contains_target(text, target_forms)
            if not ok or score < self.sim_threshold:
                continue
            if score > best_score:
                best_score = score
                best = RetrievalResult(
                    kept=True,
                    reason="ok",
                    similarity=sim,
                    method=method,
                    source_para_idx=source_para_idx,
                    target_para_idx=para_idx,
                    target_text=text,
                    matched_form=mf,
                )

        if best is not None:
            return best

        if best_ungated is not None and best_ungated[0] >= self.sim_threshold:
            return RetrievalResult(
                kept=False,
                reason="target_absent",
                similarity=float(
                    best_ungated[0]
                    + self.distance_penalty * abs(best_ungated[1] - source_para_idx)
                ),
                method=best_ungated[3],
                source_para_idx=source_para_idx,
                target_para_idx=best_ungated[1],
                target_text=best_ungated[2],
                matched_form=None,
            )

        sim = float(best_ungated[0] + self.distance_penalty * abs(
            best_ungated[1] - source_para_idx
        )) if best_ungated else 0.0
        return RetrievalResult(
            kept=False,
            reason="low_similarity",
            similarity=max(sim, 0.0),
            method=best_ungated[3] if best_ungated else "none",
            source_para_idx=source_para_idx,
            target_para_idx=best_ungated[1] if best_ungated else None,
            target_text=best_ungated[2] if best_ungated else None,
            matched_form=None,
        )

    def retrieve(
        self,
        source_text: str,
        source_para_idx: int,
        target_paragraphs: Sequence[str],
        target_forms: set[str],
        equal_counts: bool,
    ) -> RetrievalResult:
        source_emb = self.encode([source_text])[0]
        return self.retrieve_from_embeddings(
            source_emb=source_emb,
            source_para_idx=source_para_idx,
            target_paragraphs=target_paragraphs,
            target_forms=target_forms,
            equal_counts=equal_counts,
        )
