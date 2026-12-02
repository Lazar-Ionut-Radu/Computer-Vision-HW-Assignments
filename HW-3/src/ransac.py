from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class RansacLineSegment:
    """A fitted line segment in D-dimensional space.

    Attributes:
        origin (np.ndarray): Centroid of the segment's inliers.
        tangent (np.ndarray): Unit vector direction along the line.
        normal (np.ndarray | None): Unit normal vector perpendicular to the line. Exists when in 2
            dimensions, otherwise None.
        start (np.ndarray): Start endpoint of the segment.
        end (np.ndarray): End endpoint of the segment.
        inlier_indices (np.ndarray): Indices of the supporting points in the input array.
        length (float): Euclidean length between `start` and `end`.
        rms_error (float): Root-mean-square orthogonal distance of segment inliers to the line.
    """

    origin: np.ndarray
    tangent: np.ndarray
    normal: Optional[np.ndarray]
    start: np.ndarray
    end: np.ndarray
    inlier_indices: np.ndarray
    length: float
    rms_error: float = 0.0


def fit_line_total_least_squares(
    points: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Fits a line to a set of N-D points using Total Least Squares (orthogonal SVD)."""
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] < 2:
        raise ValueError("'points' must be a 2D array of shape (K, D) with K >= 2")

    origin = points.mean(axis=0)
    centered = points - origin

    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    tangent = vt[0]
    tangent /= np.linalg.norm(tangent)

    normal = (
        np.array([-tangent[1], tangent[0]], dtype=np.float64)
        if points.shape[1] == 2
        else None
    )
    return origin, tangent, normal


def line_residuals(
    points: np.ndarray,
    origin: np.ndarray,
    tangent: np.ndarray,
) -> np.ndarray:
    """Computes orthogonal Euclidean distances from points to a N-D line."""
    diff = points - origin
    proj = diff @ tangent
    perp = diff - np.outer(proj, tangent)
    return np.linalg.norm(perp, axis=-1)


def _split_into_segments(
    points: np.ndarray,
    inlier_indices: np.ndarray,
    origin: np.ndarray,
    tangent: np.ndarray,
    max_gap: Optional[float],
    min_inliers: int,
    max_rms_error: Optional[float] = None,
    max_point_error: Optional[float] = None,
) -> list[RansacLineSegment]:
    """Splits infinite-line inliers at gaps, refits each segment, and rejects high-error fits."""
    inlier_points = points[inlier_indices]
    s = (inlier_points - origin) @ tangent
    order = np.argsort(s)
    s_sorted = s[order]

    if max_gap is not None and len(order) > 1:
        splits = np.flatnonzero(np.diff(s_sorted) > max_gap) + 1
        clusters = np.split(order, splits)
    else:
        clusters = [order]

    segments: list[RansacLineSegment] = []
    for cluster in clusters:
        if len(cluster) < min_inliers:
            continue

        cluster_idx = inlier_indices[cluster]
        cluster_points = points[cluster_idx]

        seg_origin, seg_tangent, seg_normal = fit_line_total_least_squares(cluster_points)
        residuals = line_residuals(cluster_points, seg_origin, seg_tangent)
        rms_error = float(np.sqrt(np.mean(residuals ** 2)))

        # Reject poor or noisy/bridged fits
        if max_rms_error is not None and rms_error > max_rms_error:
            continue
        if max_point_error is not None and float(residuals.max()) > max_point_error:
            continue

        seg_s = (cluster_points - seg_origin) @ seg_tangent
        s_min, s_max = float(seg_s.min()), float(seg_s.max())

        segments.append(
            RansacLineSegment(
                origin=seg_origin,
                tangent=seg_tangent,
                normal=seg_normal,
                start=seg_origin + s_min * seg_tangent,
                end=seg_origin + s_max * seg_tangent,
                inlier_indices=cluster_idx,
                length=s_max - s_min,
                rms_error=rms_error,
            )
        )

    return segments


def ransac_line(
    points: np.ndarray,
    dist_thresh: float = 1.5,
    max_trials: int = 1000,
    min_inliers: int = 10,
    confidence: float = 0.99,
    rng: int | np.random.Generator | None = None,
) -> tuple[Optional[tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]], np.ndarray]:
    """Fits a single dominant N-D line using adaptive RANSAC (saturating score) + TLS."""
    points = np.asarray(points, dtype=np.float64)
    n_points = len(points)
    if n_points < max(2, min_inliers):
        return None, np.empty(0, dtype=int)

    generator = np.random.default_rng(rng)
    thresh_sq = dist_thresh ** 2
    best_score = 0.0
    best_inliers = np.empty(0, dtype=int)

    n_trials = max_trials
    sample_count = 0
    log_fail_prob = np.log(1.0 - confidence)

    while sample_count < n_trials:
        idx1 = int(generator.integers(0, n_points))
        idx2 = int(generator.integers(0, n_points - 1))
        if idx2 >= idx1:
            idx2 += 1

        diff = points[idx2] - points[idx1]
        norm = np.linalg.norm(diff)
        if norm < 1e-12:
            sample_count += 1
            continue

        tangent = diff / norm
        dists = line_residuals(points, points[idx1], tangent)
        inlier_mask = dists <= dist_thresh
        inliers = np.flatnonzero(inlier_mask)

        if len(inliers) >= min_inliers:
            score = float(np.sum(thresh_sq / (thresh_sq + dists[inlier_mask] ** 2)))

            if score > best_score:
                best_score = score
                best_inliers = inliers

                w = best_score / n_points
                if w >= 1.0:
                    n_trials = sample_count + 1
                elif w > 0.0:
                    denom = np.log1p(-(w ** 2))
                    if denom < 0.0:
                        est_trials = int(np.ceil(log_fail_prob / denom))
                        n_trials = min(max_trials, est_trials)

        sample_count += 1

    if len(best_inliers) < min_inliers:
        return None, np.empty(0, dtype=int)

    origin, tangent, normal = fit_line_total_least_squares(points[best_inliers])
    final_inliers = np.flatnonzero(line_residuals(points, origin, tangent) <= dist_thresh)

    if len(final_inliers) < min_inliers:
        return None, np.empty(0, dtype=int)

    origin, tangent, normal = fit_line_total_least_squares(points[final_inliers])
    return (origin, tangent, normal), final_inliers


def sequential_ransac_lines(
    points: np.ndarray,
    dist_thresh: float = 1.5,
    max_gap: Optional[float] = 5.0,
    min_inliers: int = 15,
    max_lines: int = 50,
    max_trials: int = 1000,
    confidence: float = 0.99,
    max_empty_rounds: int = 10,
    max_rms_error: Optional[float] = None,
    max_point_error: Optional[float] = None,
    rng: int | np.random.Generator | None = None,
) -> list[RansacLineSegment]:
    """Detects multiple finite line segments via sequential RANSAC and TLS refitting."""
    points = np.asarray(points, dtype=np.float64)
    generator = np.random.default_rng(rng)
    active_mask = np.ones(len(points), dtype=bool)
    segments: list[RansacLineSegment] = []
    empty_rounds = 0

    while len(segments) < max_lines and empty_rounds < max_empty_rounds:
        active_idx = np.flatnonzero(active_mask)
        if len(active_idx) < min_inliers:
            break

        active_points = points[active_idx]
        model, local_inliers = ransac_line(
            active_points,
            dist_thresh=dist_thresh,
            max_trials=max_trials,
            min_inliers=min_inliers,
            confidence=confidence,
            rng=generator,
        )

        if model is None:
            break

        origin, tangent, _ = model
        round_segments = _split_into_segments(
            active_points,
            local_inliers,
            origin=origin,
            tangent=tangent,
            max_gap=max_gap,
            min_inliers=min_inliers,
            max_rms_error=max_rms_error,
            max_point_error=max_point_error,
        )

        if not round_segments:
            empty_rounds += 1
            continue

        empty_rounds = 0
        for seg in round_segments:
            if len(segments) >= max_lines:
                break
            global_inliers = active_idx[seg.inlier_indices]
            seg.inlier_indices = global_inliers
            active_mask[global_inliers] = False
            segments.append(seg)

    segments.sort(key=lambda seg: seg.length, reverse=True)
    return segments


def detect_lines(
    edges: np.ndarray,
    **ransac_kwargs,
) -> list[RansacLineSegment]:
    """Extracts line segments directly from a binary edge map."""
    points = np.argwhere(edges > 0)
    return sequential_ransac_lines(points, **ransac_kwargs)