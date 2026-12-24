"""Gallery identity representation and Top-K gait matching."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class GalleryIdentity:
    identity_id: int
    name: str
    embedding: np.ndarray  # [C, P], same layout as SkeletonGait++ output
    source: str
    track_id: int
    num_frames: int = 0
    valid_pose_frames: int = 0
    valid_silhouette_frames: int = 0
    aliases: List[str] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)
    window_embeddings: Optional[List[np.ndarray]] = None

    def to_dict(self, include_embedding: bool = False) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "identity_id": self.identity_id,
            "name": self.name,
            "source": self.source,
            "track_id": self.track_id,
            "num_frames": self.num_frames,
            "valid_pose_frames": self.valid_pose_frames,
            "valid_silhouette_frames": self.valid_silhouette_frames,
            "aliases": list(self.aliases),
        }
        if include_embedding:
            data["embedding"] = self.embedding.tolist()
        return data


@dataclass
class MatchCandidate:
    rank: int
    identity_id: int
    identity_name: str
    distance: float
    score: float
    source: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rank": self.rank,
            "identity_id": self.identity_id,
            "identity": self.identity_name,
            "distance": float(self.distance),
            "score": float(self.score),
            "source": self.source,
        }


@dataclass
class MatchResult:
    top_k: List[MatchCandidate]
    status: str  # "reliable" or "unknown"
    reliable: bool = True
    frames_used: Optional[int] = None

    @property
    def best(self) -> Optional[MatchCandidate]:
        return self.top_k[0] if self.top_k else None

    @property
    def best_name(self) -> Optional[str]:
        best = self.best
        return best.identity_name if best is not None else None

    @property
    def best_distance(self) -> Optional[float]:
        best = self.best
        return best.distance if best is not None else None

    @property
    def best_score(self) -> Optional[float]:
        best = self.best
        return best.score if best is not None else None

    @property
    def matched(self) -> bool:
        return self.reliable and self.status == "reliable" and len(self.top_k) > 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "reliable": self.reliable,
            "matched": self.matched,
            "best_match": self.best_name,
            "best_distance": self.best_distance,
            "best_score": self.best_score,
            "frames_used": self.frames_used,
            "top_k": [candidate.to_dict() for candidate in self.top_k],
        }


class GaitMatcher:
    """Compare probe embeddings with gallery identities using OpenGait's metric."""

    def __init__(
        self,
        inference,
        identities: List[GalleryIdentity],
        top_k: int = 3,
        match_threshold: Optional[float] = None,
    ) -> None:
        if not identities:
            raise ValueError("Cannot create a matcher with an empty gallery.")
        if int(top_k) < 1:
            raise ValueError("top_k must be >= 1")
        self.inference = inference
        self.identities = list(identities)
        self.requested_top_k = int(top_k)
        self.effective_top_k = min(int(top_k), len(self.identities))
        self.match_threshold = (
            None if match_threshold is None else float(match_threshold)
        )
        self.metric = str(getattr(inference, "metric", "euc")).lower()
        self.gallery_embeddings = np.stack(
            [identity.embedding for identity in self.identities], axis=0
        ).astype(np.float32)
        # Flatten gallery template windows and remember their identity owner so
        # a probe is scored against the closest temporal window of each identity
        # (matching the offline evaluation protocol).
        flat_windows: List[np.ndarray] = []
        flat_owners: List[int] = []
        for identity_index, identity in enumerate(self.identities):
            windows = identity.window_embeddings
            if not windows:
                windows = [identity.embedding]
            for window_embedding in windows:
                flat_windows.append(np.asarray(window_embedding, dtype=np.float32))
                flat_owners.append(identity_index)
        self._gallery_windows = np.stack(flat_windows, axis=0).astype(np.float32)
        self._gallery_window_owners = np.asarray(flat_owners, dtype=np.int64)

        if self.requested_top_k > len(self.identities):
            import logging

            logging.getLogger(__name__).warning(
                "top_k=%d is larger than gallery size %d; using %d.",
                self.requested_top_k,
                len(self.identities),
                self.effective_top_k,
            )

    @property
    def num_identities(self) -> int:
        return len(self.identities)

    def distances(self, embedding: np.ndarray) -> np.ndarray:
        window_distances = self.inference.compute_distances(
            embedding, self._gallery_windows
        )[0]
        window_distances = np.asarray(window_distances, dtype=np.float32).reshape(-1)
        if window_distances.shape[0] != self._gallery_window_owners.shape[0]:
            raise RuntimeError(
                f"Metric returned {window_distances.shape[0]} distances for "
                f"{self._gallery_windows.shape[0]} gallery windows."
            )
        distances = np.full(
            (len(self.identities),), np.inf, dtype=np.float32
        )
        for owner in range(len(self.identities)):
            mask = self._gallery_window_owners == owner
            if np.any(mask):
                distances[owner] = float(np.min(window_distances[mask]))
        if not np.any(np.isfinite(distances)):
            raise RuntimeError("All gallery distances are non-finite.")
        return distances

    def score_from_distance(self, distance: float) -> float:
        distance = float(distance)
        if not math.isfinite(distance):
            return 0.0
        if self.metric == "cos":
            # cuda_dist for cosine returns 1 - mean cosine similarity.
            return float(1.0 - distance)
        # Euclidean cuda_dist returns a per-bin average distance; map it to a
        # bounded, higher-is-better display score.
        return float(1.0 / (1.0 + max(0.0, distance)))

    def result_from_distances(
        self,
        distances: np.ndarray,
        frames_used: Optional[int] = None,
    ) -> MatchResult:
        distances = np.asarray(distances, dtype=np.float32).reshape(-1)
        finite = np.isfinite(distances)
        if not np.any(finite):
            raise RuntimeError("All gallery distances are non-finite.")
        order = [
            idx
            for idx in np.argsort(np.where(finite, distances, np.inf), kind="stable")
            if finite[idx]
        ][: self.effective_top_k]
        candidates: List[MatchCandidate] = []
        for rank, index in enumerate(order, start=1):
            identity = self.identities[int(index)]
            distance = float(distances[int(index)])
            candidates.append(
                MatchCandidate(
                    rank=rank,
                    identity_id=identity.identity_id,
                    identity_name=identity.name,
                    distance=distance,
                    score=self.score_from_distance(distance),
                    source=identity.source,
                )
            )
        best = candidates[0]
        status = "reliable"
        if self.match_threshold is not None and best.distance > self.match_threshold:
            status = "unknown"
        return MatchResult(
            top_k=candidates,
            status=status,
            reliable=True,
            frames_used=frames_used,
        )

    def match_embedding(
        self, embedding: np.ndarray, frames_used: Optional[int] = None
    ) -> MatchResult:
        return self.result_from_distances(
            self.distances(embedding), frames_used=frames_used
        )
