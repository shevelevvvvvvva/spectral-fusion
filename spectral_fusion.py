from __future__ import annotations
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import nnls
from scipy.signal import find_peaks, fftconvolve

import spectral_scan_v5 as v5


@dataclass(frozen=True)
class tri_ShapeSettings:
    min_side_s: float = 0.55
    max_side_search_s: float = 4.5


def tri_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or len(b) < 3:
        return 0.0
    a = np.asarray(a, dtype=float) - float(np.mean(a))
    b = np.asarray(b, dtype=float) - float(np.mean(b))
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / norm) if norm > 1e-10 else 0.0


def tri_shape_curve_from_activity(activity: np.ndarray, hop: float, smooth_s: float) -> np.ndarray:
    return gaussian_filter1d(np.maximum(np.asarray(activity, dtype=float), 0.0), smooth_s / hop)


def tri_fit_triangle(
    shape: np.ndarray, t: np.ndarray, index: int, left_ip: float, right_ip: float
) -> dict[str, float]:
    l = max(0, int(np.floor(left_ip)))
    r = min(len(shape) - 1, int(np.ceil(right_ip)))
    p = int(index)
    left_s = float(t[p] - t[l])
    right_s = float(t[r] - t[p])
    span = float(t[r] - t[l])
    invalid = dict(
        shape_score=0.0,
        rise_corr=0.0,
        fall_corr=0.0,
        left_duration_s=left_s,
        right_duration_s=right_s,
        shape_width_s=span,
        shape_left_s=float(t[l]),
        shape_right_s=float(t[r]),
    )
    if p <= l or p >= r:
        return invalid
    observed = shape[l : r + 1]
    baseline = np.linspace(observed[0], observed[-1], len(observed))
    positive = np.maximum(observed - baseline, 0)
    triangle = np.interp(np.arange(l, r + 1), [l, p, r], [0, 1, 0])
    similarity = max(0.0, tri_corr(positive, triangle))
    rise = max(0.0, tri_corr(t[l : p + 1], positive[: p - l + 1]))
    fall = max(0.0, -tri_corr(t[p : r + 1], positive[p - l :]))
    score = 0.6 * similarity + 0.2 * rise + 0.2 * fall
    return dict(
        shape_score=float(score),
        rise_corr=float(rise),
        fall_corr=float(fall),
        left_duration_s=left_s,
        right_duration_s=right_s,
        shape_width_s=span,
        shape_left_s=float(t[l]),
        shape_right_s=float(t[r]),
    )


def tri_triangle_bounds(
    shape: np.ndarray, p: int, hop: float, cfg: tri_ShapeSettings
) -> tuple[int, int]:
    limit = max(2, round(cfg.max_side_search_s / hop))
    min_side = max(2, round(cfg.min_side_s / hop))
    l0 = max(0, p - limit)
    l1 = max(l0, p - min_side)
    r0 = min(len(shape) - 1, p + min_side)
    r1 = min(len(shape) - 1, p + limit)
    if l1 < l0 or r1 < r0:
        return (p, p)
    l = l0 + int(np.argmin(shape[l0 : l1 + 1]))
    r = r0 + int(np.argmin(shape[r0 : r1 + 1]))
    return (l, r)


def tri_existing_peak_indices(t: np.ndarray, rows: list[dict]) -> list[int]:
    return [int(np.argmin(np.abs(t - r["peak_s"]))) for r in rows]


@dataclass(frozen=True)
class v2_ImprovedSettings:
    smooth_s: float = 0.26
    min_height: float = 2.6
    min_prominence: float = 0.95
    min_distance_s: float = 0.72
    min_width_s: float = 0.85
    max_width_s: float = 9.0
    min_side_s: float = 0.27
    max_side_search_s: float = 3.8
    min_shape_score: float = 0.73
    min_side_corr: float = 0.55
    min_relief: float = 0.15
    min_band_score: float = 0.67
    min_band_corr: float = 0.52
    min_band_amplitude: float = 0.2
    max_band_offset_s: float = 0.8
    min_coverage: float = 0.21
    min_low_coverage: float = 0.21
    min_mid_coverage: float = 0.12
    min_excess_db: float = 2.6
    min_broadband: float = 0.85
    min_broadband_duration_s: float = 0.38
    min_short_height: float = 3.8
    min_short_broadband: float = 1.2
    min_short_band_amp: float = 0.35
    min_short_coverage: float = 0.27
    min_short_excess: float = 3.1
    near_s: float = 8.0
    dedup_s: float = 0.75
    min_valley_fraction: float = 0.12
    min_band_rebound: float = 0.25
    min_renewed_fraction: float = 0.16
    min_shallow_valley_fraction: float = 0.065
    shallow_min_band_rebound: float = 0.48
    shallow_min_renewed_fraction: float = 0.28
    shallow_min_relative_height: float = 0.37
    dense_min_valley_fraction: float = 0.12
    dense_min_renewed_2db: float = 0.55
    dense_min_rebound_low: float = 0.27
    dense_min_rebound_mid: float = 0.35
    dense_min_relative_height: float = 0.58
    dense_max_separation_s: float = 3.2
    min_close_peak_height_fraction: float = 0.2
    weaker_later_ratio: float = 0.65
    weaker_later_min_valley: float = 0.2
    weaker_later_min_renewal: float = 0.23
    weaker_later_min_rebound: float = 0.4
    context_bin_db: float = 3.0
    neighbour_min_separation_s: float = 0.7
    neighbour_min_prominence: float = 0.32
    neighbour_min_relative_height: float = 0.34


def v2_band_shape(curve, t, p, l, r, hop, cfg):
    smooth = gaussian_filter1d(np.asarray(curve, dtype=float), 0.24 / hop)
    if not l < p < r:
        return {
            "ok": False,
            "score": 0.0,
            "amplitude": 0.0,
            "rise": 0.0,
            "fall": 0.0,
            "peak_offset_s": np.inf,
            "rebound": 0.0,
        }
    rad = max(1, int(round(cfg.max_band_offset_s / hop)))
    bp = max(l, p - rad) + int(np.argmax(smooth[max(l, p - rad) : min(r, p + rad) + 1]))
    positive = np.maximum(smooth[l : r + 1] - np.linspace(smooth[l], smooth[r], r - l + 1), 0.0)
    tri = np.interp(np.arange(l, r + 1), [l, bp, r], [0, 1, 0])
    score = max(0.0, tri_corr(positive, tri))
    rise = max(0.0, tri_corr(t[l : bp + 1], positive[: bp - l + 1]))
    fall = max(0.0, -tri_corr(t[bp : r + 1], positive[bp - l :]))
    amp = float(smooth[bp] - max(smooth[l], smooth[r]))
    offset = abs(float(t[bp] - t[p]))
    ok = (
        score >= cfg.min_band_score
        and rise >= cfg.min_band_corr
        and (fall >= cfg.min_band_corr)
        and (amp >= cfg.min_band_amplitude)
        and (offset <= cfg.max_band_offset_s)
    )
    return dict(
        ok=bool(ok),
        score=float(score),
        amplitude=amp,
        rise=float(rise),
        fall=float(fall),
        peak_offset_s=offset,
        rebound=amp,
    )


def v2_renewed_fraction(f, residual, valley, peak, hop, threshold_db=3.0):
    mask = (f >= 5) & (f <= 50)
    if not np.any(mask):
        return 0.0
    rad = max(1, int(round(0.25 / hop)))

    def profile(index):
        return np.median(
            residual[mask, max(0, index - rad) : min(residual.shape[1], index + rad + 1)], axis=1
        )

    return float(np.mean(profile(peak) - profile(valley) >= threshold_db))


def v2_neighbour_evidence(
    p, q, shape, band_low, band_mid, f, residual, hop, cfg: v2_ImprovedSettings
):
    if p == q:
        return dict(
            independent=False,
            valley_drop=0.0,
            renewed_fraction=0.0,
            renewed_fraction_2db=0.0,
            rebound_low=0.0,
            rebound_mid=0.0,
            relative_height=1.0,
            reason="duplicate",
            separation_path="duplicate",
        )
    a, b = sorted((p, q))
    valley = a + int(np.argmin(shape[a : b + 1]))
    smaller = min(shape[p], shape[q])
    bigger = max(shape[p], shape[q])
    valley_drop = max(0.0, float((smaller - shape[valley]) / max(smaller, 1e-09)))
    relative_height = float(smaller / max(bigger, 1e-09))
    later = b
    rb_low = float(band_low[later] - band_low[valley])
    rb_mid = float(band_mid[later] - band_mid[valley])
    renew = v2_renewed_fraction(f, residual, valley, later, hop, cfg.context_bin_db)
    renew_2db = v2_renewed_fraction(f, residual, valley, later, hop, 2.0)
    normal = (
        valley_drop >= cfg.min_valley_fraction
        and rb_low >= cfg.min_band_rebound
        and (rb_mid >= cfg.min_band_rebound)
        and (renew >= cfg.min_renewed_fraction)
        and (relative_height >= cfg.min_close_peak_height_fraction)
    )
    shallow = (
        valley_drop >= cfg.min_shallow_valley_fraction
        and rb_low >= cfg.shallow_min_band_rebound
        and (rb_mid >= cfg.shallow_min_band_rebound)
        and (renew >= cfg.shallow_min_renewed_fraction)
        and (relative_height >= cfg.shallow_min_relative_height)
    )
    dense = (
        abs(p - q) * hop <= cfg.dense_max_separation_s
        and valley_drop >= cfg.dense_min_valley_fraction
        and (rb_low >= cfg.dense_min_rebound_low)
        and (rb_mid >= cfg.dense_min_rebound_mid)
        and (renew_2db >= cfg.dense_min_renewed_2db)
        and (relative_height >= cfg.dense_min_relative_height)
    )
    independent = normal or shallow or dense
    path = (
        "normal_renewal"
        if normal
        else "shallow_strong_renewal" if shallow else "dense_pair_2db" if dense else "none"
    )
    reason = (
        "ok"
        if independent
        else (
            "tail_no_renewal"
            if renew < cfg.min_renewed_fraction and renew_2db < cfg.dense_min_renewed_2db
            else "no_independent_two_band_rise"
        )
    )
    return dict(
        independent=bool(independent),
        valley_drop=valley_drop,
        renewed_fraction=renew,
        renewed_fraction_2db=renew_2db,
        rebound_low=rb_low,
        rebound_mid=rb_mid,
        relative_height=relative_height,
        reason=reason,
        separation_path=path,
    )


def v2__candidate_peaks(shape, low, mid, hop, cfg):
    activity_peaks, _ = find_peaks(
        shape,
        height=cfg.min_height,
        prominence=cfg.min_prominence,
        distance=max(1, int(round(cfg.min_distance_s / hop))),
    )
    low_peak, _ = find_peaks(
        low, prominence=0.3, distance=max(1, int(round(cfg.min_distance_s / hop)))
    )
    mid_peak, _ = find_peaks(
        mid, prominence=0.3, distance=max(1, int(round(cfg.min_distance_s / hop)))
    )
    rad = max(1, int(round(0.65 / hop)))
    merged = {int(x): "activity" for x in activity_peaks}
    for lp in low_peak:
        close = [int(mp) for mp in mid_peak if abs(int(mp) - int(lp)) <= rad]
        if not close:
            continue
        mid_idx = min(close, key=lambda mp: abs(mp - int(lp)))
        near = max(1, int(round(0.35 / hop)))
        mid_point = (int(lp) + mid_idx) // 2
        start = max(0, mid_point - near)
        stop = min(len(shape), mid_point + near + 1)
        p = start + int(np.argmax(shape[start:stop]))
        if shape[p] < cfg.min_height:
            continue
        if not any((abs(p - x) <= rad // 2 for x in merged)):
            merged[p] = "two_band"
    return sorted(merged.items())


def v2_overlap_aware_bounds(shape, peak, hop, cfg):
    l, r = tri_triangle_bounds(
        shape,
        peak,
        hop,
        tri_ShapeSettings(min_side_s=cfg.min_side_s, max_side_search_s=cfg.max_side_search_s),
    )
    peaklist, props = find_peaks(
        shape,
        prominence=cfg.neighbour_min_prominence,
        distance=max(1, int(round(cfg.neighbour_min_separation_s / hop))),
    )
    for other, prom in zip(peaklist, props["prominences"]):
        other = int(other)
        if (
            other == peak
            or abs(other - peak) * hop > cfg.max_side_search_s
            or shape[other] < cfg.neighbour_min_relative_height * shape[peak]
        ):
            continue
        a, b = sorted((other, peak))
        valley = a + int(np.argmin(shape[a : b + 1]))
        if other < peak and valley > l and ((peak - valley) * hop >= cfg.min_side_s):
            l = valley
        elif other > peak and valley < r and ((valley - peak) * hop >= cfg.min_side_s):
            r = valley
    return (l, r)


def v2_rescue_candidates(
    f, t, activity, broadband, residual, v5_events, bands, cfg: v2_ImprovedSettings | None = None
):
    cfg = cfg or v2_ImprovedSettings()
    hop = float(np.median(np.diff(t)))
    shape = tri_shape_curve_from_activity(activity, hop, cfg.smooth_s)
    low = gaussian_filter1d(np.asarray(bands["5-30 Hz"], dtype=float), 0.24 / hop)
    mid = gaussian_filter1d(np.asarray(bands["20-50 Hz"], dtype=float), 0.24 / hop)
    candidates = v2__candidate_peaks(shape, low, mid, hop, cfg)
    nearest_existing = tri_existing_peak_indices(t, v5_events)
    accepted = []
    checked = []
    for p, origin in sorted(candidates, key=lambda item: (-shape[item[0]], item[0])):
        l, r = v2_overlap_aware_bounds(shape, p, hop, cfg)
        geom = tri_fit_triangle(shape, t, p, l, r)
        band_lo = v2_band_shape(bands["5-30 Hz"], t, p, l, r, hop, cfg)
        band_hi = v2_band_shape(bands["20-50 Hz"], t, p, l, r, hop, cfg)
        feat = v5.features(f, t, residual, broadband, p)
        relief = min(shape[p] - shape[l], shape[p] - shape[r]) / max(shape[p], 1e-09)
        reason = "ok"
        if (
            geom["shape_width_s"] < cfg.min_width_s
            or geom["shape_width_s"] > cfg.max_width_s
            or geom["left_duration_s"] < cfg.min_side_s
            or (geom["right_duration_s"] < cfg.min_side_s)
        ):
            reason = "invalid_triangle_duration"
        elif (
            geom["shape_score"] < cfg.min_shape_score
            or geom["rise_corr"] < cfg.min_side_corr
            or geom["fall_corr"] < cfg.min_side_corr
            or (relief < cfg.min_relief)
        ):
            reason = "not_independent_triangle_shape"
        elif not (band_lo["ok"] and band_hi["ok"]):
            reason = "not_two_band_triangle"
        elif (
            broadband[p] < cfg.min_broadband
            or feat["spectral_coverage"] < cfg.min_coverage
            or feat["low_band_coverage"] < cfg.min_low_coverage
            or (feat["mid_band_coverage"] < cfg.min_mid_coverage)
            or (feat["mean_spectral_excess_db"] < cfg.min_excess_db)
            or (feat["broadband_duration_s"] < cfg.min_broadband_duration_s)
        ):
            reason = "weak_spectral_confirmation"
        short = geom["shape_width_s"] < 1.55
        if (
            reason == "ok"
            and short
            and (
                shape[p] < cfg.min_short_height
                or broadband[p] < cfg.min_short_broadband
                or min(band_lo["amplitude"], band_hi["amplitude"]) < cfg.min_short_band_amp
                or (feat["spectral_coverage"] < cfg.min_short_coverage)
                or (feat["mean_spectral_excess_db"] < cfg.min_short_excess)
            )
        ):
            reason = "short_requires_stronger_spectrum"
        evidence = {
            "valley_drop": float("nan"),
            "renewed_fraction": float("nan"),
            "renewed_fraction_2db": float("nan"),
            "rebound_low": float("nan"),
            "rebound_mid": float("nan"),
            "relative_height": float("nan"),
            "separation_path": "not_applicable",
        }
        if reason == "ok":
            if nearest_existing:
                closest = min(nearest_existing, key=lambda q: abs(t[q] - t[p]))
                distance = abs(float(t[closest] - t[p]))
                if distance <= cfg.dedup_s:
                    reason = "matches_accepted_v5_or_improved"
                elif distance <= cfg.near_s:
                    evidence = v2_neighbour_evidence(
                        p, closest, shape, low, mid, f, residual, hop, cfg
                    )
                    if not evidence["independent"]:
                        reason = evidence["reason"]
                    elif (
                        p > closest
                        and shape[p] < cfg.weaker_later_ratio * shape[closest]
                        and (evidence["separation_path"] != "dense_pair_2db")
                        and (
                            evidence["valley_drop"] < cfg.weaker_later_min_valley
                            or evidence["renewed_fraction"] < cfg.weaker_later_min_renewal
                            or min(evidence["rebound_low"], evidence["rebound_mid"])
                            < cfg.weaker_later_min_rebound
                        )
                    ):
                        reason = "weak_tail_without_independent_reexcitation"
        row = dict(
            region=0,
            start_s=geom["shape_left_s"],
            peak_s=float(t[p]),
            end_s=geom["shape_right_s"],
            score=float(activity[p]),
            broadband_score=float(broadband[p]),
            selection_path="triangle_v2",
            candidate_origin=origin,
            side_relief=float(relief),
            low_band_triangle_score=band_lo["score"],
            mid_band_triangle_score=band_hi["score"],
            low_band_peak_amplitude=band_lo["amplitude"],
            mid_band_peak_amplitude=band_hi["amplitude"],
            band_peak_offset_low_s=band_lo["peak_offset_s"],
            band_peak_offset_mid_s=band_hi["peak_offset_s"],
            **geom,
            **{k: v for k, v in feat.items() if k != "reason"},
            **{k: v for k, v in evidence.items() if k != "independent" and k != "reason"},
            reason=reason,
        )
        checked.append(row)
        if reason == "ok":
            accepted.append(row)
            nearest_existing.append(p)
    return (
        sorted(accepted, key=lambda x: x["peak_s"]),
        sorted(checked, key=lambda x: x["peak_s"]),
        shape,
    )


@dataclass(frozen=True)
class v3_DenseSettings:
    smooth_s: float = 0.18
    min_distance_s: float = 0.75
    min_two_band_prominence: float = 0.18
    max_band_peak_offset_s: float = 0.5
    min_joint_peak_height: float = 1.75
    min_joint_prominence: float = 0.35
    max_side_search_s: float = 3.6
    min_side_s: float = 0.25
    min_duration_s: float = 0.7
    max_duration_s: float = 7.5
    min_shape_score: float = 0.65
    min_side_corr: float = 0.4
    min_band_score: float = 0.55
    min_band_corr: float = 0.38
    min_band_amp: float = 0.15
    min_broadband: float = 0.78
    min_coverage: float = 0.19
    min_low_coverage: float = 0.19
    min_mid_coverage: float = 0.1
    min_excess_db: float = 2.4
    min_bb_duration: float = 0.3
    minimum_overlap_s: float = 0.72
    near_s: float = 6.0
    min_relative_height: float = 0.3
    min_valley_drop: float = 0.075
    min_rebound_low: float = 0.18
    min_rebound_mid: float = 0.23
    min_renewed_2db: float = 0.28
    min_renewed_3db: float = 0.12
    weaker_later_ratio: float = 0.62
    weaker_later_min_renewed_2db: float = 0.43
    weaker_later_min_rebound: float = 0.34


def v3_candidate_peaks(shape, low, mid, hop, cfg: v3_DenseSettings):
    distance = max(1, int(round(cfg.min_distance_s / hop)))
    lps, _ = find_peaks(low, prominence=cfg.min_two_band_prominence, distance=distance)
    mps, _ = find_peaks(mid, prominence=cfg.min_two_band_prominence, distance=distance)
    aps, _ = find_peaks(shape, prominence=cfg.min_joint_prominence, distance=distance)
    lim = int(round(cfg.max_band_peak_offset_s / hop))
    merged = []
    for lp in lps:
        mid_choices = [int(mp) for mp in mps if abs(int(lp) - int(mp)) <= lim]
        if not mid_choices:
            continue
        mp = min(mid_choices, key=lambda n: abs(n - int(lp)))
        centre = (int(lp) + mp) // 2
        radius = max(1, int(round(0.3 / hop)))
        l = max(0, centre - radius)
        r = min(len(shape), centre + radius + 1)
        p = l + int(np.argmax(shape[l:r]))
        if shape[p] < cfg.min_joint_peak_height:
            continue
        if not any((abs(p - x) < max(1, int(round(0.35 / hop))) for x in merged)):
            merged.append(p)
    for p in aps:
        if shape[p] < cfg.min_joint_peak_height:
            continue
        if any((abs(p - x) < int(round(0.35 / hop)) for x in merged)):
            continue
        if any((abs(int(p) - lp) <= lim for lp in lps)) and any(
            (abs(int(p) - mp) <= lim for mp in mps)
        ):
            merged.append(int(p))
    return sorted(merged)


def v3_event_bounds(shape, peak, all_peaks, hop, cfg):
    n = len(shape)
    horizon = max(3, int(round(cfg.max_side_search_s / hop)))
    min_side = max(2, int(round(cfg.min_side_s / hop)))
    left = max(0, peak - horizon)
    right = min(n - 1, peak + horizon)
    for other in all_peaks:
        if other == peak:
            continue
        a, b = sorted((peak, int(other)))
        if b - a < min_side * 2:
            continue
        valley = a + int(np.argmin(shape[a : b + 1]))
        if other < peak and valley >= left and (peak - valley >= min_side):
            left = max(left, valley)
        if other > peak and valley <= right and (valley - peak >= min_side):
            right = min(right, valley)
    if peak - left >= min_side:
        left = left + int(np.argmin(shape[left : max(left + 1, peak - min_side + 1)]))
    if right - peak >= min_side:
        r0 = min(n - 1, peak + min_side)
        right = r0 + int(np.argmin(shape[r0 : right + 1]))
    return (left, right)


def v3_rescue_candidates(
    f, t, activity, broadband, residual, baseline_events, bands, cfg: v3_DenseSettings | None = None
):
    cfg = cfg or v3_DenseSettings()
    hop = float(np.median(np.diff(t)))
    shape = tri_shape_curve_from_activity(activity, hop, cfg.smooth_s)
    lo = gaussian_filter1d(np.asarray(bands["5-30 Hz"], float), cfg.smooth_s / hop)
    mid = gaussian_filter1d(np.asarray(bands["20-50 Hz"], float), cfg.smooth_s / hop)
    proposals = v3_candidate_peaks(shape, lo, mid, hop, cfg)
    existing = tri_existing_peak_indices(t, baseline_events)
    all_peaks = sorted(set(proposals + existing))
    checked = []
    accepted = []
    for p in sorted(proposals, key=lambda p: (-shape[p], p)):
        l, r = v3_event_bounds(shape, p, all_peaks, hop, cfg)
        geom = tri_fit_triangle(shape, t, p, l, r)
        bcfg = v2_ImprovedSettings(
            min_band_score=cfg.min_band_score,
            min_band_corr=cfg.min_band_corr,
            min_band_amplitude=cfg.min_band_amp,
            max_band_offset_s=cfg.max_band_peak_offset_s,
        )
        band_lo = v2_band_shape(bands["5-30 Hz"], t, p, l, r, hop, bcfg)
        band_mid = v2_band_shape(bands["20-50 Hz"], t, p, l, r, hop, bcfg)
        feat = v5.features(f, t, residual, broadband, p)
        close = min(existing, key=lambda x: abs(t[x] - t[p])) if existing else None
        sep = float(abs(t[p] - t[close])) if close is not None else np.nan
        evidence = {
            "valley_drop": float("nan"),
            "renewed_fraction": float("nan"),
            "renewed_fraction_2db": float("nan"),
            "rebound_low": float("nan"),
            "rebound_mid": float("nan"),
            "relative_height": float("nan"),
            "separation_path": "isolated",
        }
        reason = "ok"
        if close is not None and sep < cfg.minimum_overlap_s:
            reason = "near_existing_detection"
        elif (
            geom["shape_width_s"] < cfg.min_duration_s
            or geom["shape_width_s"] > cfg.max_duration_s
            or geom["left_duration_s"] < cfg.min_side_s
            or (geom["right_duration_s"] < cfg.min_side_s)
        ):
            reason = "dense_invalid_duration"
        elif (
            geom["shape_score"] < cfg.min_shape_score
            or geom["rise_corr"] < cfg.min_side_corr
            or geom["fall_corr"] < cfg.min_side_corr
        ):
            reason = "dense_not_triangle_shape"
        elif not (band_lo["ok"] and band_mid["ok"]):
            reason = "dense_no_two_band_shape"
        elif (
            broadband[p] < cfg.min_broadband
            or feat["spectral_coverage"] < cfg.min_coverage
            or feat["low_band_coverage"] < cfg.min_low_coverage
            or (feat["mid_band_coverage"] < cfg.min_mid_coverage)
            or (feat["mean_spectral_excess_db"] < cfg.min_excess_db)
            or (feat["broadband_duration_s"] < cfg.min_bb_duration)
        ):
            reason = "dense_weak_spectrum"
        if reason == "ok" and close is not None and (sep < cfg.near_s):
            ncfg = v2_ImprovedSettings()
            evidence = v2_neighbour_evidence(p, close, shape, lo, mid, f, residual, hop, ncfg)
            renewed_ok = (
                evidence["renewed_fraction_3db"]
                if "renewed_fraction_3db" in evidence
                else evidence["renewed_fraction"]
            ) >= cfg.min_renewed_3db
            renewed_ok |= (
                evidence["renewed_fraction_2db"] >= 0.55
                and evidence["rebound_low"] >= 0.26
                and (evidence["rebound_mid"] >= 0.3)
            )
            strong = (
                evidence["valley_drop"] >= cfg.min_valley_drop
                and evidence["relative_height"] >= cfg.min_relative_height
                and (evidence["rebound_low"] >= cfg.min_rebound_low)
                and (evidence["rebound_mid"] >= cfg.min_rebound_mid)
                and (evidence["renewed_fraction_2db"] >= cfg.min_renewed_2db)
                and renewed_ok
            )
            if strong and p > close and (shape[p] < cfg.weaker_later_ratio * shape[close]):
                strong = (
                    evidence["renewed_fraction_2db"] >= cfg.weaker_later_min_renewed_2db
                    and min(evidence["rebound_low"], evidence["rebound_mid"])
                    >= cfg.weaker_later_min_rebound
                )
            if not strong:
                reason = "dense_no_independent_renewal"
        row = dict(
            region=0,
            start_s=geom["shape_left_s"],
            peak_s=float(t[p]),
            end_s=geom["shape_right_s"],
            score=float(activity[p]),
            broadband_score=float(broadband[p]),
            selection_path="triangle_v3",
            candidate_origin="dense_two_band_peak",
            **geom,
            low_band_triangle_score=band_lo["score"],
            mid_band_triangle_score=band_mid["score"],
            low_band_peak_amplitude=band_lo["amplitude"],
            mid_band_peak_amplitude=band_mid["amplitude"],
            nearest_accepted_distance_s=sep,
            **{k: v for k, v in feat.items() if k != "reason"},
            **{k: v for k, v in evidence.items() if k not in ("reason", "independent")},
            reason=reason,
        )
        checked.append(row)
        if reason == "ok":
            accepted.append(row)
            existing.append(p)
    return (
        sorted(accepted, key=lambda x: x["peak_s"]),
        sorted(checked, key=lambda x: x["peak_s"]),
        shape,
    )


@dataclass(frozen=True)
class v4_TemplateSettings:
    min_separation_s: float = 0.85
    propose_distance_s: float = 0.75
    context_s: float = 2.4
    frequency_min_hz: float = 7.0
    frequency_max_hz: float = 75.0
    freq_step_hz: float = 2.0
    sample_hop_s: float = 0.2
    spectrum_offset_db: float = 2.0
    smooth_frequency_hz: float = 1.2
    smooth_time_s: float = 0.18
    max_templates: int = 5
    min_template_coverage: float = 0.22
    min_template_similarity: float = 0.58
    min_isolated_similarity: float = 0.69
    min_accepted_psd_similarity: float = 0.75
    min_independent_activity: float = 1.25
    min_raw_column_height: float = 0.15
    min_raw_column_prominence: float = 0.07
    raw_column_max_from_existing_s: float = 3.25
    min_similarity_prominence: float = 0.055
    min_band_peak_ratio: float = 0.13
    min_local_coverage: float = 0.21
    min_broadband_score: float = 0.75
    min_spectral_excess_db: float = 2.1
    min_broadband_duration_s: float = 0.25
    min_renewal_fraction_2db: float = 0.22
    min_renewal_fraction_3db: float = 0.1
    min_two_band_rebound: float = 0.17
    min_valley_fraction: float = 0.04
    max_neighbour_s: float = 6.0
    min_two_template_gain: float = 0.095
    min_secondary_amplitude_ratio: float = 0.17
    min_isolated_shape_score: float = 0.48
    min_new_spectral_ridge: float = 0.16
    multi_fit_radius_s: float = 5.0
    multi_fit_max_neighbours: int = 3
    close_pair_max_separation_s: float = 2.8
    close_pair_min_gain: float = 0.24
    close_pair_min_flexible_gain: float = 0.23
    close_pair_min_secondary_ratio: float = 0.16
    close_pair_min_residual_similarity: float = 0.78
    close_pair_min_spectral_compactness: float = 0.12


def v4_spectral_image(f, t, residual, cfg: v4_TemplateSettings):
    f = np.asarray(f, float)
    t = np.asarray(t, float)
    if len(t) < 10 or residual.shape != (len(f), len(t)):
        raise ValueError("Incorrect residual spectrogram size")
    hop = float(np.median(np.diff(t)))
    raw = np.asarray(residual, float)
    smooth = gaussian_filter1d(
        raw, cfg.smooth_frequency_hz / max(float(np.median(np.diff(f))), 1e-09), axis=0
    )
    smooth = gaussian_filter1d(smooth, cfg.smooth_time_s / hop, axis=1)
    inds = np.where((f >= cfg.frequency_min_hz) & (f <= cfg.frequency_max_hz))[0]
    if len(inds) < 8:
        raise ValueError("Too few frequency bins in residual spectrogram")
    bins = []
    for lo in np.arange(cfg.frequency_min_hz, cfg.frequency_max_hz + 1e-06, cfg.freq_step_hz):
        ix = inds[(f[inds] >= lo) & (f[inds] < lo + cfg.freq_step_hz)]
        if len(ix):
            bins.append(np.mean(smooth[ix], axis=0))
    step = max(1, int(round(cfg.sample_hop_s / hop)))
    x = np.maximum(np.stack(bins)[:, ::step] - cfg.spectrum_offset_db, 0)
    x = np.minimum(x, 18.0)
    return (t[::step], x)


def v4_make_template(image, pos, half):
    if pos - half < 0 or pos + half >= image.shape[1]:
        return None
    patch = image[:, pos - half : pos + half + 1].copy()
    floor = np.percentile(np.concatenate([patch[:, :3], patch[:, -3:]], axis=1), 20, axis=1)
    patch = np.maximum(patch - floor[:, None], 0.0)
    norm = float(np.linalg.norm(patch))
    if norm < 1e-05:
        return None
    return patch / norm


def v4_template_library(f, t, residual, v5_events, all_events, cfg: v4_TemplateSettings):
    time, image = v4_spectral_image(f, t, residual, cfg)
    step = float(np.median(np.diff(time)))
    half = max(3, int(round(cfg.context_s / step)))

    def indices(rows):
        out = []
        for row in rows:
            try:
                p = int(np.argmin(abs(time - float(row["peak_s"]))))
            except (KeyError, ValueError, TypeError):
                continue
            if p - half < 0 or p + half >= len(time):
                continue
            score = float(row.get("score", 0) or 0)
            coverage = float(row.get("spectral_coverage", 0.0) or 0)
            out.append((p, score, coverage))
        return out

    sample = indices(v5_events)
    sample = [z for z in sample if z[2] >= cfg.min_template_coverage] or sample
    if not sample:
        sample = indices(all_events)
    sample.sort(key=lambda z: (-z[1], z[0]))
    distinct = []
    for p, score, cov in sample:
        if all((abs(p - old) > half for old in distinct)):
            distinct.append(p)
        if len(distinct) >= cfg.max_templates:
            break
    templates = [v4_make_template(image, p, half) for p in distinct]
    templates = [a for a in templates if a is not None]
    if len(templates) >= 2:
        avg = np.median(np.stack(templates), axis=0)
        avg /= max(float(np.linalg.norm(avg)), 1e-10)
        templates.insert(0, avg)
    return (time, image, templates)


def v4_similarity_series(image, templ):
    width = templ.shape[1]
    num = fftconvolve(image, templ[:, ::-1], mode="same", axes=1).sum(axis=0)
    sq = fftconvolve(np.sum(image * image, axis=0), np.ones(width), mode="same")
    return np.clip(num / np.sqrt(np.maximum(sq, 1e-12)), 0.0, 1.0)


def v4__freq_profile(f, residual, p, hop):
    ix = (f >= 7) & (f <= 70)
    radius = max(1, int(round(0.24 / hop)))
    return np.median(
        residual[ix, max(0, p - radius) : min(residual.shape[1], p + radius + 1)], axis=1
    )


def v4_independence(p, neighbour, shape, low, mid, f, residual, hop):
    a, b = sorted((p, neighbour))
    valley = a + int(np.argmin(shape[a : b + 1]))
    lesser = min(float(shape[p]), float(shape[neighbour]))
    valley_fraction = max(0.0, (lesser - float(shape[valley])) / max(lesser, 1e-08))
    profile = v4__freq_profile(f, residual, p, hop) - v4__freq_profile(f, residual, valley, hop)
    renewed2 = float(np.mean(profile >= 2.0))
    renewed3 = float(np.mean(profile >= 3.0))
    rebound_low = float(low[p] - low[valley])
    rebound_mid = float(mid[p] - mid[valley])
    return dict(
        valley_fraction=valley_fraction,
        renewed_fraction_2db=renewed2,
        renewed_fraction_3db=renewed3,
        rebound_low=rebound_low,
        rebound_mid=rebound_mid,
        interpeak_valley_s=float(valley * hop),
    )


def v4__add_shifted_template(dest, templ, loc):
    half = templ.shape[1] // 2
    left = max(0, loc - half)
    right = min(dest.shape[1], loc + half + 1)
    if right > left:
        dest[:, left:right] += templ[:, left - (loc - half) : right - (loc - half)]


def v4_compare_one_two(image, template, baseline_i, candidate_i):
    half = template.shape[1] // 2
    l = max(0, min(baseline_i, candidate_i) - half - 2)
    r = min(image.shape[1], max(baseline_i, candidate_i) + half + 3)
    if r - l < 4:
        return (0.0, 0.0)
    target = image[:, l:r]
    a = np.zeros_like(target)
    b = np.zeros_like(target)
    v4__add_shifted_template(a, template, baseline_i - l)
    v4__add_shifted_template(b, template, candidate_i - l)
    u = a.ravel()
    v = b.ravel()
    y = target.ravel()
    base = max(float(np.dot(u, u)), 1e-10)
    coeff = max(0.0, float(np.dot(u, y)) / base)
    err1 = float(np.dot(y - coeff * u, y - coeff * u))
    weights, _ = nnls(np.column_stack([u, v]), y)
    error = float(np.dot(y - weights[0] * u - weights[1] * v, y - weights[0] * u - weights[1] * v))
    gain = max(0.0, (err1 - error) / max(err1, 1e-09))
    ratio = float(weights[1] / max(weights[0], 1e-09))
    return (gain, ratio)


def v4__shifted_template_on_interval(template, centre, start, stop, shape):
    out = np.zeros(shape, float)
    half = template.shape[1] // 2
    a = max(start, centre - half)
    b = min(stop, centre + half + 1)
    if b > a:
        out[:, a - start : b - start] = template[:, a - (centre - half) : b - (centre - half)]
    return out


def v4__warped_template(template, centre, start, stop, side, stretch, shape):
    axis = np.arange(template.shape[1]) - (template.shape[1] - 1) / 2
    times = np.arange(start, stop) - centre
    warped = times.astype(float)
    if side == "right":
        warped[times > 0] /= stretch
    if side == "left":
        warped[times < 0] /= stretch
    arr = np.stack([np.interp(warped, axis, row, left=0.0, right=0.0) for row in template])
    return arr


def v4_flexible_single_source_gain(
    image, templates, coarse_time, existing_times, candidate_j, cfg: v4_TemplateSettings
):
    centers = sorted(
        (int(np.argmin(abs(coarse_time - float(s)))) for s in existing_times),
        key=lambda k: abs(k - candidate_j),
    )
    step = float(np.median(np.diff(coarse_time)))
    centers = [c for c in centers if abs(c - candidate_j) * step <= cfg.multi_fit_radius_s]
    centers = centers[: cfg.multi_fit_max_neighbours]
    if not centers:
        return 0.0
    clean = min(
        templates,
        key=lambda tem: abs(
            float(
                np.dot(tem.sum(axis=0), np.arange(tem.shape[1]) - (tem.shape[1] - 1) * 0.5)
                / max(tem.sum(), 1e-10)
            )
        ),
    )
    half = clean.shape[1] // 2
    start = max(0, min(centers + [candidate_j]) - half - 2)
    stop = min(image.shape[1], max(centers + [candidate_j]) + half + 3)
    shape = (image.shape[0], stop - start)
    y = image[:, start:stop].ravel()
    side = "right" if candidate_j > centers[0] else "left"
    fixed = [
        v4__shifted_template_on_interval(clean, c, start, stop, shape).ravel() for c in centers[1:]
    ]
    candidate = v4__shifted_template_on_interval(clean, candidate_j, start, stop, shape).ravel()
    null_err = float("inf")
    two_err = float("inf")
    for stretch in (1.0, 1.3, 1.65, 2.15, 2.8):
        nearest = v4__warped_template(clean, centers[0], start, stop, side, stretch, shape).ravel()
        base = np.column_stack([nearest] + fixed)
        weights, _ = nnls(base, y)
        err0 = float(np.dot(y - base @ weights, y - base @ weights))
        if err0 < null_err:
            null_err = err0
        two = np.column_stack([base, candidate])
        weights, _ = nnls(two, y)
        err1 = float(np.dot(y - two @ weights, y - two @ weights))
        if err1 < two_err:
            two_err = err1
    return max(0.0, (null_err - two_err) / max(null_err, 1e-09))


def v4_compare_existing_vs_candidate(
    image, templates, coarse_time, existing_times, candidate_j, chosen, cfg: v4_TemplateSettings
):
    centers = sorted(
        (int(np.argmin(abs(coarse_time - float(s)))) for s in existing_times),
        key=lambda k: abs(k - candidate_j),
    )
    step = float(np.median(np.diff(coarse_time)))
    centers = [c for c in centers if abs(c - candidate_j) * step <= cfg.multi_fit_radius_s]
    centers = centers[: cfg.multi_fit_max_neighbours]
    if not centers:
        return (0.0, 0.0, np.zeros_like(image), 0.0)
    half = templates[0].shape[1] // 2
    start = max(0, min(centers + [candidate_j]) - half - 2)
    stop = min(image.shape[1], max(centers + [candidate_j]) + half + 3)
    shape = (image.shape[0], stop - start)
    target = image[:, start:stop]

    def time_centre_bias(tem):
        col = tem.sum(axis=0)
        axis = np.arange(len(col)) - (len(col) - 1) * 0.5
        return abs(float(np.dot(col, axis) / max(col.sum(), 1e-10)))

    clean = min(templates, key=time_centre_bias)
    baseline = [
        v4__shifted_template_on_interval(clean, c, start, stop, shape).ravel() for c in centers
    ]
    u = np.column_stack(baseline)
    y = target.ravel()
    baseline_weights, _ = nnls(u, y)
    prediction = (u @ baseline_weights).reshape(shape)
    err0 = float(np.sum((target - prediction) ** 2))
    candidate = v4__shifted_template_on_interval(clean, candidate_j, start, stop, shape)
    v = candidate.ravel()
    weights, _ = nnls(np.column_stack([u, v]), y)
    err1 = float(np.sum((y - np.column_stack([u, v]) @ weights) ** 2))
    gain = max(0.0, (err0 - err1) / max(err0, 1e-09))
    ratio = float(weights[-1] / max(weights[0], 1e-09))
    remainder = np.maximum(target - prediction, 0.0)
    full = np.zeros_like(image)
    full[:, start:stop] = remainder
    contribution = float(weights[-1] * np.linalg.norm(v) / max(np.linalg.norm(y), 1e-09))
    return (gain, ratio, full, contribution)


def v4_original_spectral_ridge(f, residual, p, hop):
    radius = max(3, int(round(0.65 / hop)))
    if p - radius - 2 < 0 or p + radius + 3 >= residual.shape[1]:
        return 0.0
    bands = (f >= 12) & (f <= 68)
    z = gaussian_filter1d(np.asarray(residual[bands], float), 0.12 / hop, axis=1)
    left = np.mean(z[:, p - radius - 1 : p - radius + 2], axis=1)
    centre = np.mean(z[:, p - 1 : p + 2], axis=1)
    right = np.mean(z[:, p + radius - 1 : p + radius + 2], axis=1)
    return float(np.mean((centre > left + 0.5) & (centre > right + 0.5)))


def v4_residual_spectral_structure(remainder, j, step):
    if j < 2 or j >= remainder.shape[1] - 2:
        return dict(compactness=0.0, low_compactness=0.0, mid_compactness=0.0)
    z = gaussian_filter1d(remainder, max(0.08 / step, 0.5), axis=1)
    gap = max(2, round(0.7 / step))
    left = max(0, j - gap)
    right = min(z.shape[1] - 1, j + gap)
    centre = np.mean(z[:, max(0, j - 1) : min(z.shape[1], j + 2)], axis=1)
    before = np.mean(z[:, max(0, left - 1) : min(z.shape[1], left + 2)], axis=1)
    after = np.mean(z[:, max(0, right - 1) : min(z.shape[1], right + 2)], axis=1)
    pulse = (centre > 1.0) & (centre > before + 0.35) & (centre > after + 0.35)
    low = pulse[2:13]
    mid = pulse[13:30]
    return dict(
        compactness=float(pulse[2:30].mean()),
        low_compactness=float(low.mean()),
        mid_compactness=float(mid.mean()),
    )


def v4_original_broadband_curvature(f, residual, p, hop):
    select = (np.asarray(f) >= 12) & (np.asarray(f) <= 68)
    ff = np.asarray(f)[select]
    z = gaussian_filter1d(np.asarray(residual)[select], max(0.22 / hop, 1.0), axis=1)
    gap = max(2, int(round(0.5 / hop)))
    if p < gap or p + gap >= z.shape[1]:
        return dict(low_curvature=0.0, high_curvature=0.0)
    d = 2 * z[:, p] - z[:, p - gap] - z[:, p + gap]
    strong = z[:, p] > 2.0
    lo = (ff >= 13) & (ff <= 30)
    hi = (ff >= 35) & (ff <= 65)
    return dict(
        low_curvature=float(np.mean((d[lo] > 0.35) & strong[lo])),
        high_curvature=float(np.mean((d[hi] > 0.35) & strong[hi])),
    )


def v4_two_band_original_columns(image, step):
    if image.shape[1] < 11:
        return np.zeros(image.shape[1], float)
    short = gaussian_filter1d(image, max(0.12 / step, 0.5), axis=1)
    wide = gaussian_filter1d(short, max(0.9 / step, 1.0), axis=1)
    novelty = np.maximum(short - wide, 0.0)
    low = novelty[4:13]
    high = novelty[14:29]
    mask_lo = (short[4:13] > 1.15) & (low > 0.34)
    mask_hi = (short[14:29] > 1.15) & (high > 0.34)
    return np.sqrt(np.mean(mask_lo, axis=0) * np.mean(mask_hi, axis=0))


def v4_offset_band_columns(image, step):
    if image.shape[1] < 11:
        return np.array([], dtype=int)
    short = gaussian_filter1d(image, max(0.12 / step, 0.5), axis=1)
    wide = gaussian_filter1d(short, max(0.9 / step, 1.0), axis=1)
    novelty = np.maximum(short - wide, 0.0)
    low = np.mean((short[4:13] > 1.15) & (novelty[4:13] > 0.34), axis=0)
    high = np.mean((short[14:29] > 1.15) & (novelty[14:29] > 0.34), axis=0)
    distance = max(1, round(0.8 / step))
    left, _ = find_peaks(low, height=0.32, prominence=0.12, distance=distance)
    right, _ = find_peaks(high, height=0.25, prominence=0.10, distance=distance)
    offset = max(1, round(0.55 / step))
    proposed = []
    for i in left:
        nearby = [int(j) for j in right if abs(int(j) - int(i)) <= offset]
        if not nearby:
            continue
        j = max(nearby, key=lambda j: high[j])

        lo, hi = sorted((int(i), int(j)))
        centre = lo + int(np.argmax(low[lo : hi + 1] + high[lo : hi + 1]))
        proposed.append(centre)
    return np.asarray(sorted(set(proposed)), dtype=int)


def v4_residual_after_accepted(image, templates, time, accepted):
    result = image.copy()
    if not templates or not accepted:
        return result
    template = templates[0]
    half = template.shape[1] // 2
    locations = sorted(
        set((int(np.argmin(abs(time - float(x["peak_s"])))) for x in accepted if "peak_s" in x)),
        key=lambda i: -float(np.sum(image[:, max(0, i - 2) : i + 3])),
    )
    for centre in locations:
        left = max(0, centre - half)
        right = min(result.shape[1], centre + half + 1)
        part = template[:, left - (centre - half) : right - (centre - half)]
        power = float(np.sum(part * part))
        if power < 1e-09:
            continue
        weight = max(0.0, float(np.sum(result[:, left:right] * part)) / power)
        result[:, left:right] = np.maximum(result[:, left:right] - weight * part, 0.0)
    return result


def v4_rescue_candidates(
    f,
    t,
    activity,
    broadband,
    residual,
    bands,
    v5_events,
    accepted_v3,
    cfg: v4_TemplateSettings | None = None,
):
    cfg = cfg or v4_TemplateSettings()
    coarse_time, image, templates = v4_template_library(f, t, residual, v5_events, accepted_v3, cfg)
    if not templates:
        return ([], [], np.zeros_like(t, float))
    hop = float(np.median(np.diff(t)))
    coarse_hop = float(np.median(np.diff(coarse_time)))
    similarities = np.stack([v4_similarity_series(image, tmp) for tmp in templates])
    best = np.max(similarities, axis=0)
    best_id = np.argmax(similarities, axis=0)
    deb_image = v4_residual_after_accepted(image, templates, coarse_time, accepted_v3)
    deb_sims = np.stack([v4_similarity_series(deb_image, tmp) for tmp in templates])
    deb_best = np.max(deb_sims, axis=0)
    deb_id = np.argmax(deb_sims, axis=0)
    distance = max(1, int(round(cfg.propose_distance_s / coarse_hop)))
    raw_peaks, _ = find_peaks(
        best,
        height=cfg.min_template_similarity,
        prominence=cfg.min_similarity_prominence,
        distance=distance,
    )
    recovered_peaks, _ = find_peaks(deb_best, height=0.66, prominence=0.09, distance=distance)
    from_residual = np.mean(deb_image[4:29], axis=0)
    from_residual = gaussian_filter1d(from_residual, max(0.12 / coarse_hop, 0.5))
    column_peaks, _ = find_peaks(from_residual, prominence=0.62, height=1.12, distance=distance)
    original_column = v4_two_band_original_columns(image, coarse_hop)
    original_peaks, _ = find_peaks(
        original_column,
        height=cfg.min_raw_column_height,
        prominence=cfg.min_raw_column_prominence,
        distance=distance,
    )
    existing = tri_existing_peak_indices(t, accepted_v3)
    shape = tri_shape_curve_from_activity(activity, hop, 0.2)
    low = gaussian_filter1d(np.asarray(bands["5-30 Hz"], float), 0.18 / hop)
    mid = gaussian_filter1d(np.asarray(bands["20-50 Hz"], float), 0.18 / hop)
    raw_candidates = []
    proposals = {}
    for mode, indices in [
        ("template", raw_peaks),
        ("deblended", recovered_peaks),
        ("spectral_column", column_peaks),
        ("raw_psd_column", original_peaks),
    ]:
        for j in indices:
            p = int(np.argmin(np.abs(t - coarse_time[j])))
            if len(existing) and min((abs(t[p] - t[e]) for e in existing)) < cfg.min_separation_s:
                continue
            if mode == "raw_psd_column":
                if (
                    not len(existing)
                    or min((abs(t[p] - t[e]) for e in existing))
                    > cfg.raw_column_max_from_existing_s
                ):
                    continue
                if max(float(best[j]), float(deb_best[j])) < cfg.min_accepted_psd_similarity:
                    continue
            confidence = float(
                deb_best[j] if mode not in ("template", "raw_psd_column") else best[j]
            )
            which = int(deb_id[j] if mode != "template" else best_id[j])
            old = proposals.get(p)
            preference = {"template": 0, "spectral_column": 1, "raw_psd_column": 2, "deblended": 3}
            if old is None or (preference[mode], confidence) > (preference[old[4]], old[0]):
                proposals[p] = (confidence, p, int(j), which, mode)
    raw_candidates = list(proposals.values())
    accepted = []
    checked = []
    for confidence, p, j, which, mode in sorted(raw_candidates, reverse=True):
        sim = float(best[j])
        nearest = min(existing, key=lambda z: abs(t[z] - t[p])) if existing else None
        sep = float(abs(t[p] - t[nearest])) if nearest is not None else float("nan")
        feat = v5.features(f, t, residual, broadband, p)
        radius = max(2, int(round(2.2 / hop)))
        l = max(0, p - radius)
        r = min(len(t) - 1, p + radius)
        l = max(0, p - radius) + int(
            np.argmin(shape[max(0, p - radius) : max(0, p - int(round(0.3 / hop))) + 1])
        )
        rs = min(len(t) - 1, p + max(2, int(round(0.3 / hop))))
        r = rs + int(np.argmin(shape[rs : min(len(t), p + radius + 1)]))
        geom = tri_fit_triangle(shape, t, p, l, r)
        score_lo = max(0.0, float(low[p] - min(low[l], low[r])))
        score_mid = max(0.0, float(mid[p] - min(mid[l], mid[r])))
        independent = {
            "valley_fraction": float("nan"),
            "renewed_fraction_2db": float("nan"),
            "renewed_fraction_3db": float("nan"),
            "rebound_low": float("nan"),
            "rebound_mid": float("nan"),
            "interpeak_valley_s": float("nan"),
        }
        gain = float("nan")
        amplitude_ratio = float("nan")
        multi_gain = float("nan")
        multi_ratio = float("nan")
        multi_fraction = float("nan")
        flex_gain = float("nan")
        ridge = float("nan")
        compactness = {
            "compactness": float("nan"),
            "low_compactness": float("nan"),
            "mid_compactness": float("nan"),
        }
        reason = "ok"
        if nearest is not None and sep < cfg.min_separation_s:
            reason = "v4_duplicate_existing"
        elif float(activity[p]) < cfg.min_independent_activity:
            reason = "v4_weak_independent_activity"
        elif (
            feat["spectral_coverage"] < cfg.min_local_coverage
            or feat["mean_spectral_excess_db"] < cfg.min_spectral_excess_db
            or broadband[p] < cfg.min_broadband_score
            or (feat["broadband_duration_s"] < cfg.min_broadband_duration_s)
        ):
            reason = "v4_weak_broadband_structure"
        elif min(score_lo, score_mid) < cfg.min_band_peak_ratio:
            reason = "v4_no_two_band_peak"
        elif nearest is None or sep >= cfg.max_neighbour_s:
            if (
                sim < cfg.min_isolated_similarity
                or geom["shape_score"] < cfg.min_isolated_shape_score
            ):
                reason = "v4_isolated_unconvincing_shape"
        else:
            independent = v4_independence(p, nearest, shape, low, mid, f, residual, hop)
            nearby_baseline = int(np.argmin(abs(coarse_time - t[nearest])))
            gain, amplitude_ratio = v4_compare_one_two(image, templates[which], nearby_baseline, j)
            traditional = (
                independent["valley_fraction"] >= cfg.min_valley_fraction
                and independent["renewed_fraction_2db"] >= cfg.min_renewal_fraction_2db
                and (independent["renewed_fraction_3db"] >= cfg.min_renewal_fraction_3db)
                and (
                    min(independent["rebound_low"], independent["rebound_mid"])
                    >= cfg.min_two_band_rebound
                )
                and (gain >= cfg.min_two_template_gain)
                and (amplitude_ratio >= cfg.min_secondary_amplitude_ratio)
            )
            deblended = (
                mode == "deblended"
                and deb_best[j] >= 0.8
                and (sim >= 0.56)
                and (independent["valley_fraction"] >= 0.065)
                and (min(independent["rebound_low"], independent["rebound_mid"]) >= 0.32)
                and (gain >= 0.26)
                and (amplitude_ratio >= 0.32)
            )
            deeply_overlapped = (
                mode == "deblended"
                and sep >= 1.2
                and (deb_best[j] >= 0.85)
                and (sim >= 0.4)
                and (geom["shape_score"] >= 0.64)
                and (gain >= 0.58)
                and (amplitude_ratio >= 0.12)
            )
            if not (traditional or deblended or deeply_overlapped):
                reason = "v4_no_independent_spectral_event"
        if (
            reason in ("v4_no_independent_spectral_event", "v4_no_two_band_peak")
            and nearest is not None
            and (cfg.min_separation_s <= sep <= cfg.close_pair_max_separation_s)
            and (mode in ("deblended", "spectral_column", "raw_psd_column"))
            and (float(deb_best[j]) >= cfg.close_pair_min_residual_similarity)
        ):
            multi_gain, multi_ratio, leftover, multi_fraction = v4_compare_existing_vs_candidate(
                image, templates, coarse_time, [float(t[e]) for e in existing], j, which, cfg
            )
            compactness = v4_residual_spectral_structure(leftover, j, coarse_hop)
            flex_gain = v4_flexible_single_source_gain(
                image, templates, coarse_time, [float(t[e]) for e in existing], j, cfg
            )
            ridge = v4_original_spectral_ridge(f, residual, p, hop)
            left_flank = any(
                (t[e] < t[p] - 0.5 and t[p] - t[e] < cfg.multi_fit_radius_s for e in existing)
            )
            right_flank = any(
                (t[e] > t[p] + 0.5 and t[e] - t[p] < cfg.multi_fit_radius_s for e in existing)
            )
            flanked = (
                left_flank
                and right_flank
                and (ridge >= cfg.min_new_spectral_ridge)
                and (multi_gain >= 0.45)
                and (multi_fraction >= 0.19)
                and (multi_ratio >= 0.2)
                and (compactness["compactness"] >= 0.24)
                and (min(compactness["low_compactness"], compactness["mid_compactness"]) >= 0.14)
            )
            one_neighbour = (
                reason != "v4_no_two_band_peak"
                and multi_gain >= cfg.close_pair_min_gain
                and (flex_gain >= cfg.close_pair_min_flexible_gain)
                and (multi_ratio >= cfg.close_pair_min_secondary_ratio)
                and (multi_fraction >= 0.12)
                and (compactness["compactness"] >= cfg.close_pair_min_spectral_compactness)
                and (min(compactness["low_compactness"], compactness["mid_compactness"]) >= 0.08)
            )
            raw_shoulder = (
                mode == "raw_psd_column"
                and original_column[j] >= cfg.min_raw_column_height
                and (max(sim, float(deb_best[j])) >= cfg.min_accepted_psd_similarity)
                and (ridge >= 0.18)
                and (multi_gain >= 0.19)
                and (flex_gain >= 0.16)
                and (multi_ratio >= 0.12)
                and (multi_fraction >= 0.1)
                and (compactness["compactness"] >= 0.11)
                and (min(compactness["low_compactness"], compactness["mid_compactness"]) >= 0.075)
            )
            direct_original = (
                mode == "raw_psd_column"
                and original_column[j] >= 0.34
                and (max(sim, float(deb_best[j])) >= cfg.min_accepted_psd_similarity)
                and (geom["shape_score"] >= 0.62)
                and (multi_gain >= 0.4)
                and (flex_gain >= 0.085)
                and (multi_ratio >= 0.12)
                and (multi_fraction >= 0.1)
                and (min(score_lo, score_mid) >= 0.5)
            )
            if flanked or one_neighbour or raw_shoulder or direct_original:
                reason = "ok"
                mode = (
                    "raw_spectral_shoulder_rescue"
                    if raw_shoulder or direct_original
                    else "close_pair_spectral_rescue"
                )
        curvature = dict(low_curvature=float("nan"), high_curvature=float("nan"))
        if reason == "ok" and nearest is not None and (sep <= cfg.raw_column_max_from_existing_s):
            curvature = v4_original_broadband_curvature(f, residual, p, hop)
            compact_shape_override = (
                geom["shape_score"] >= 0.8
                and np.isfinite(multi_gain)
                and (multi_gain >= 0.55)
                and np.isfinite(flex_gain)
                and (flex_gain >= 0.28)
            )
            if (
                min(curvature.values()) < 0.15
                and v4_original_spectral_ridge(f, residual, p, hop) < 0.18
                and (original_column[j] < 0.34)
                and (not compact_shape_override)
            ):
                reason = "v4_no_independent_broadband_curvature"
        if reason == "ok" and max(sim, float(deb_best[j])) < cfg.min_accepted_psd_similarity:
            reason = "v4_low_psd_template_similarity"
        row = dict(
            region=0,
            start_s=geom["shape_left_s"],
            peak_s=float(t[p]),
            end_s=geom["shape_right_s"],
            score=float(activity[p]),
            broadband_score=float(broadband[p]),
            selection_path="triangle_v4",
            candidate_origin="spectral_template_split",
            shape_score=geom["shape_score"],
            rise_corr=geom["rise_corr"],
            fall_corr=geom["fall_corr"],
            shape_width_s=geom["shape_width_s"],
            template_similarity=sim,
            residual_template_similarity=float(deb_best[j]),
            proposal_mode=mode,
            template_number=int(which),
            template_fit_gain=gain,
            secondary_amplitude_ratio=amplitude_ratio,
            multi_template_gain=multi_gain,
            multi_secondary_ratio=multi_ratio,
            multi_template_contribution=multi_fraction,
            flexible_null_gain=flex_gain,
            original_spectral_ridge_fraction=ridge,
            raw_column_score=float(original_column[j]),
            **curvature,
            **compactness,
            nearest_accepted_distance_s=sep,
            low_band_peak_amplitude=score_lo,
            mid_band_peak_amplitude=score_mid,
            **independent,
            **{k: v for k, v in feat.items() if k != "reason"},
            reason=reason,
        )
        checked.append(row)
        if reason == "ok":
            accepted.append(row)
            existing.append(p)
    ordered = lambda seq: sorted(seq, key=lambda r: r["peak_s"])
    return (ordered(accepted), ordered(checked), np.interp(t, coarse_time, best))


REVIEW_TAILS = True
REVIEW_CLOSE_PAIRS = True


def _review_context(f, t, residual, baseline, additions):
    cfg = v4_TemplateSettings(multi_fit_radius_s=9.0)
    time, image, templates = v4_template_library(
        f, t, residual, baseline, baseline + additions, cfg
    )
    if not templates:
        return None
    step = float(np.median(np.diff(time)))
    raw = v4_two_band_original_columns(image, step)
    sims = np.stack([v4_similarity_series(image, template) for template in templates])
    return cfg, time, image, templates, raw, sims


def _review_measures(context, f, t, residual, candidate, neighbours):
    cfg, time, image, templates, raw, similarities = context
    j = int(np.argmin(abs(time - float(candidate))))
    p = int(np.argmin(abs(t - float(candidate))))
    which = int(np.argmax(similarities[:, j]))
    sim = float(similarities[which, j])
    gain, ratio, remainder, contribution = v4_compare_existing_vs_candidate(
        image, templates, time, neighbours, j, which, cfg
    )
    flex = v4_flexible_single_source_gain(image, templates, time, neighbours, j, cfg)
    compact = v4_residual_spectral_structure(remainder, j, float(np.median(np.diff(time))))
    curve = v4_original_broadband_curvature(f, residual, p, float(np.median(np.diff(t))))
    return dict(
        raw_column=float(raw[j]),
        template_similarity=sim,
        two_source_gain=gain,
        flexible_gain=flex,
        secondary_ratio=ratio,
        secondary_contribution=contribution,
        **compact,
        **curve,
    )


def _connected_to_stronger(t, activity, candidate, accepted):
    p = int(np.argmin(abs(t - candidate["peak_s"])))
    stronger = []
    for event in accepted:
        q = int(np.argmin(abs(t - event["peak_s"])))
        gap = abs(float(t[p] - t[q]))
        if not (0.65 <= gap <= 9.0):
            continue
        if float(activity[q]) <= 1.30 * float(activity[p]):
            continue
        lo, hi = sorted((p, q))
        valley = float(np.min(activity[lo : hi + 1]))
        if valley >= 0.35 * min(float(activity[p]), float(activity[q])):
            stronger.append((gap, event))
    return min(stronger, default=(float("inf"), None), key=lambda pair: pair[0])[1]


def _review_additions(context, f, t, activity, residual, baseline, additions):
    if context is None or not REVIEW_TAILS:
        return additions, []
    accepted = list(baseline)
    retained, rejected = [], []
    for event in sorted(additions, key=lambda e: -float(e.get("score", 0))):
        stronger = _connected_to_stronger(t, activity, event, accepted)
        if stronger is None:
            retained.append(event)
            accepted.append(event)
            continue
        measures = _review_measures(
            context, f, t, residual, event["peak_s"], [e["peak_s"] for e in accepted]
        )

        original_peak = (
            measures["raw_column"] >= 0.24
            and min(measures["low_curvature"], measures["high_curvature"]) >= 0.12
        )

        original_broadband_peak = (
            measures["raw_column"] >= 0.24
            or min(measures["low_curvature"], measures["high_curvature"]) >= 0.12
        )
        two_sources = (
            original_broadband_peak
            and measures["two_source_gain"] >= 0.22
            and measures["secondary_contribution"] >= 0.12
            and measures["flexible_gain"] >= 0.14
        )
        spectral_rebound = (
            original_broadband_peak
            and measures["compactness"] >= 0.20
            and min(measures["low_compactness"], measures["mid_compactness"]) >= 0.10
        )
        if original_peak or two_sources or spectral_rebound:
            retained.append(event)
            accepted.append(event)
        else:
            rejected.append(
                dict(
                    event,
                    reason="fusion_tail_not_independent",
                    review_neighbour_s=float(stronger["peak_s"]),
                    **{f"review_{key}": value for key, value in measures.items()},
                )
            )
    return sorted(retained, key=lambda e: e["peak_s"]), rejected


def _review_close_pairs(context, f, t, activity, broadband, residual, baseline, additions):
    if context is None or not REVIEW_CLOSE_PAIRS:
        return []
    cfg, time, image, templates, raw, similarities = context
    step = float(np.median(np.diff(time)))
    distance = max(1, round(0.85 / step))
    peaks, _ = find_peaks(raw, height=0.24, prominence=0.10, distance=distance)
    offset_peaks = v4_offset_band_columns(image, step)
    proposal_modes = {int(j): "raw_psd_review" for j in peaks}
    for j in offset_peaks:
        proposal_modes.setdefault(int(j), "offset_band_review")
    accepted = list(baseline) + list(additions)
    selected = []
    for j in sorted(proposal_modes, key=lambda k: -raw[k]):
        pos = float(time[j])
        gaps = [abs(pos - float(e["peak_s"])) for e in accepted]
        if not gaps or min(gaps) < 0.85 or min(gaps) > 3.5:
            continue
        p = int(np.argmin(abs(t - pos)))
        if activity[p] < 1.45 or broadband[p] < 0.80:
            continue
        spec = v5.features(f, t, residual, broadband, p)
        if (
            spec["spectral_coverage"] < 0.21
            or spec["mean_spectral_excess_db"] < 2.1
            or spec["low_band_coverage"] < 0.20
        ):
            continue
        measures = _review_measures(context, f, t, residual, pos, [e["peak_s"] for e in accepted])
        if not (
            measures["template_similarity"] >= 0.75
            and measures["two_source_gain"] >= 0.28
            and measures["flexible_gain"] >= 0.18
            and measures["secondary_ratio"] >= 0.15
            and measures["secondary_contribution"] >= 0.12
            and measures["compactness"] >= 0.20
            and min(measures["low_compactness"], measures["mid_compactness"]) >= 0.10
            and min(measures["low_curvature"], measures["high_curvature"]) >= 0.12
        ):
            continue
        geom_shape = tri_shape_curve_from_activity(activity, float(np.median(np.diff(t))), 0.2)
        l, r = tri_triangle_bounds(geom_shape, p, float(np.median(np.diff(t))), tri_ShapeSettings())
        geom = tri_fit_triangle(geom_shape, t, p, l, r)
        candidate = dict(
            region=0,
            start_s=geom["shape_left_s"],
            peak_s=float(t[p]),
            end_s=geom["shape_right_s"],
            score=float(activity[p]),
            broadband_score=float(broadband[p]),
            fusion_stage="v4",
            selection_path="spectral_fusion_v4",
            candidate_origin="review_closepair_2d",
            proposal_mode=proposal_modes[j],
            reason="ok",
            **{k: v for k, v in spec.items() if k != "reason"},
            **geom,
            **{f"review_{key}": value for key, value in measures.items()},
        )
        selected.append(candidate)
        accepted.append(candidate)
    return sorted(selected, key=lambda e: e["peak_s"])


@dataclass(frozen=True)
class Triangle2DSettings:
    half_widths_s: tuple[float, ...] = (0.8, 1.25, 1.9, 2.8)
    min_peak_distance_s: float = 0.75
    min_template_shape: float = 0.56
    min_peak_prominence: float = 0.055
    min_broadband_coverage: float = 0.24
    min_high_band_coverage: float = 0.16
    min_spectral_similarity: float = 0.75
    min_near_gain: float = 0.22
    min_flexible_gain: float = 0.17
    min_low_curvature: float = 0.12
    min_high_curvature: float = 0.12


def triangle_2d_proposals(image, step, cfg: Triangle2DSettings | None = None):
    cfg = cfg or Triangle2DSettings()
    from scipy.signal import fftconvolve

    image = np.asarray(image, dtype=float)
    if image.ndim != 2 or image.shape[1] < 25 or image.shape[0] < 20:
        return []
    short = gaussian_filter1d(image, max(0.13 / step, 0.5), axis=1)
    background = gaussian_filter1d(short, max(2.5 / step, 1.0), axis=1)
    novelty = np.maximum(short - background, 0.0)
    frequencies = 7.0 + 2.0 * np.arange(image.shape[0])

    freq_weight = ((frequencies >= 11) & (frequencies <= 69)).astype(float)
    novelty *= freq_weight[:, None]
    local_energy = np.sum(novelty * novelty, axis=0)
    proposals = {}
    distance = max(1, round(cfg.min_peak_distance_s / step))
    for scale in cfg.half_widths_s:
        radius = max(4, int(np.ceil(1.55 * scale / step)))
        offsets = np.arange(-radius, radius + 1) * step

        span = scale * np.clip(1.55 - 0.85 * (frequencies - 11) / 58, 0.65, 1.55)
        kernel = np.maximum(1.0 - np.abs(offsets)[None, :] / span[:, None], 0)
        kernel *= freq_weight[:, None]
        kernel /= max(float(np.linalg.norm(kernel)), 1e-12)
        matched = fftconvolve(novelty, kernel[:, ::-1], mode="same", axes=1).sum(axis=0)
        energy = fftconvolve(local_energy, np.ones(2 * radius + 1), mode="same")
        similarity = np.clip(matched / np.sqrt(np.maximum(energy, 1e-12)), 0, 1)

        peaks, props = find_peaks(
            similarity,
            height=cfg.min_template_shape,
            prominence=cfg.min_peak_prominence,
            distance=distance,
        )
        for j in peaks:
            if j < radius or j >= image.shape[1] - radius:
                continue
            old = proposals.get(int(j))
            if old is None or similarity[j] > old["triangle_2d_shape"]:
                proposals[int(j)] = dict(
                    index=int(j),
                    triangle_2d_shape=float(similarity[j]),
                    triangle_half_width_s=float(scale),
                )

    chosen = []
    for p in sorted(proposals.values(), key=lambda p: -p["triangle_2d_shape"]):
        if all(abs(p["index"] - q["index"]) * step >= cfg.min_peak_distance_s for q in chosen):
            chosen.append(p)
    return sorted(chosen, key=lambda p: p["index"])


def triangle_2d_review(
    f, t, activity, broadband, residual, baseline, additions, cfg: Triangle2DSettings | None = None
):
    cfg = cfg or Triangle2DSettings()
    if len(t) < 25:
        return [], []
    vcfg = v4_TemplateSettings(multi_fit_radius_s=9.0)
    times, image, templates = v4_template_library(
        f, t, residual, baseline, baseline + additions, vcfg
    )
    step = float(np.median(np.diff(times)))
    hop = float(np.median(np.diff(t)))
    candidates = triangle_2d_proposals(image, step, cfg)
    similarity_stack = (
        np.stack([v4_similarity_series(image, templ) for templ in templates]) if templates else None
    )
    sim = np.max(similarity_stack, axis=0) if similarity_stack is not None else np.zeros(len(times))
    selected, checked = [], []
    existing = list(baseline) + list(additions)
    for item in sorted(candidates, key=lambda r: -r["triangle_2d_shape"]):
        j = item["index"]
        pos = float(times[j])
        nearest = min((abs(pos - float(row["peak_s"])) for row in existing), default=float("inf"))
        if nearest < 0.85:
            continue
        p = int(np.argmin(np.abs(t - pos)))
        feat = v5.features(f, t, residual, broadband, p)
        coarse = image[:, j]
        low = coarse[2:12]
        high = coarse[14:29]
        low_cov = float(np.mean(low > 1.2))
        high_cov = float(np.mean(high > 1.2))
        curve = v4_original_broadband_curvature(f, residual, p, hop)
        reason = "ok"
        measures = {}
        if (
            feat["spectral_coverage"] < cfg.min_broadband_coverage
            or feat["low_band_coverage"] < 0.22
            or feat["mean_spectral_excess_db"] < 2.4
            or feat["broadband_duration_s"] < 0.35
            or broadband[p] < 0.8
            or low_cov < cfg.min_broadband_coverage
            or high_cov < cfg.min_high_band_coverage
        ):
            reason = "triangle_2d_no_broadband_structure"
        elif min(curve["low_curvature"], curve["high_curvature"]) < min(
            cfg.min_low_curvature, cfg.min_high_curvature
        ):
            reason = "triangle_2d_tail_or_no_independent_apex"
        elif nearest <= 9.0:
            measures = _review_measures(
                (vcfg, times, image, templates, np.zeros(len(times)), similarity_stack),
                f,
                t,
                residual,
                pos,
                [row["peak_s"] for row in existing],
            )
            if (
                measures["two_source_gain"] < cfg.min_near_gain
                or measures["flexible_gain"] < cfg.min_flexible_gain
                or measures["secondary_ratio"] < 0.14
                or measures["secondary_contribution"] < 0.10
                or measures["compactness"] < 0.12
                or min(measures["low_compactness"], measures["mid_compactness"]) < 0.08
            ):
                reason = "triangle_2d_not_independent_from_neighbour"

        if reason == "ok" and float(sim[j]) < cfg.min_spectral_similarity:

            min_2d = 0.80 if nearest <= 9.0 else 0.85
            if item["triangle_2d_shape"] < min_2d:
                reason = "triangle_2d_psd_and_shape_similarity"
        row = dict(
            region=0,
            peak_s=float(t[p]),
            start_s=float(t[max(0, p - int(item["triangle_half_width_s"] / hop))]),
            end_s=float(t[min(len(t) - 1, p + int(item["triangle_half_width_s"] / hop))]),
            score=float(activity[p]),
            broadband_score=float(broadband[p]),
            fusion_stage="triangle2d",
            selection_path="spectral_fusion_triangle2d",
            candidate_origin="two_dimensional_spectral_triangle",
            triangle_2d_shape=item["triangle_2d_shape"],
            triangle_half_width_s=item["triangle_half_width_s"],
            triangle_low_coverage=low_cov,
            triangle_high_coverage=high_cov,
            template_similarity=float(sim[j]),
            nearest_accepted_distance_s=nearest,
            **curve,
            **{k: v for k, v in feat.items() if k != "reason"},
            **{f"triangle_{k}": v for k, v in measures.items()},
            reason=reason,
        )
        checked.append(row)
        if reason == "ok":
            selected.append(row)
            existing.append(row)
    return sorted(selected, key=lambda e: e["peak_s"]), checked


@dataclass(frozen=True)
class SpectralObject2DSettings:
    min_separation_s: float = 0.85
    candidate_distance_s: float = 0.70
    peak_tolerance_s: float = 0.35
    prominence_radius_s: float = 4.0
    min_prominence_db: float = 1.0
    noise_factor: float = 3.5
    noise_window_s: float = 25.0
    min_width_s: float = 0.45
    max_width_s: float = 6.0
    min_frequency_span_hz: float = 18.0
    min_coherent_coverage: float = 0.27
    min_band_coverage: float = 0.20
    min_strong_coverage: float = 0.40
    min_strong_prominence_db: float = 1.6
    near_max_s: float = 5.0
    min_pair_coverage: float = 0.20
    min_near_gain: float = 0.13
    min_near_flexible_gain: float = 0.08
    shape_min_prominence_db: float = 0.55
    shape_noise_fraction: float = 0.50
    shape_min_correlation: float = 0.90
    shape_min_bandwidth_hz: float = 14.0
    shape_band_noise_factor: float = 4.5
    local_shape_min_prominence_db: float = 3.5
    local_shape_min_bandwidth_hz: float = 10.0
    local_shape_min_coverage: float = 0.12


def spectral_object2d_image(f, t, residual):
    f, t, z = np.asarray(f), np.asarray(t), np.asarray(residual, dtype=float)
    if len(f) < 2 or len(t) < 10 or z.shape != (len(f), len(t)):
        raise ValueError("Incorrect residual spectrogram size")
    if not np.isfinite(z).all() or np.any(np.diff(f) <= 0) or np.any(np.diff(t) <= 0):
        raise ValueError("Spectrogram must be finite with increasing axes")
    hop = float(np.median(np.diff(t)))
    smooth = gaussian_filter1d(z, 1.0 / float(np.median(np.diff(f))), axis=0)
    smooth = gaussian_filter1d(smooth, max(0.12 / hop, 0.5), axis=1)

    bins = [(f >= lo) & (f < lo + 2.0) for lo in np.arange(7.0, 75.1, 2.0)]
    if any(not mask.any() for mask in bins):
        raise ValueError("Object2D requires frequency bins covering 7-77 Hz")
    stride = max(1, round(0.2 / hop))
    return t[::stride], np.stack([smooth[mask].mean(axis=0) for mask in bins])[:, ::stride]


def spectral_object2d_noise(image, step, cfg, remove_slope=False):
    from scipy.ndimage import median_filter

    lag = max(1, round(0.6 / step))
    if remove_slope:

        delta = image[:, 2:] - 2 * image[:, 1:-1] + image[:, :-2]
        divisor = np.sqrt(6.0)
        padding = (1, 1)
    else:
        delta = image[:, lag:] - image[:, :-lag]
        divisor = np.sqrt(2.0)
        padding = (lag, 0)
    width = max(3, round(cfg.noise_window_s / step)) | 1
    centre = median_filter(delta, size=(1, width), mode="reflect")
    mad = median_filter(np.abs(delta - centre), size=(1, width), mode="reflect")
    sigma = 1.4826 * mad / divisor
    sigma = np.pad(sigma, ((0, 0), padding), mode="edge")
    return np.maximum(cfg.min_prominence_db, cfg.noise_factor * sigma)


def spectral_object2d_proposals(image, step, cfg: SpectralObject2DSettings | None = None):
    cfg = cfg or SpectralObject2DSettings()
    z = np.asarray(image, dtype=float)
    if z.ndim != 2 or z.shape[0] < 20 or z.shape[1] < 30:
        return []
    if not np.isfinite(step) or step <= 0 or not np.isfinite(z).all():
        raise ValueError("Finite spectrum and positive time step required")
    from scipy.ndimage import maximum_filter1d

    hz = 7.0 + 2.0 * np.arange(z.shape[0])
    valid = (hz >= 11) & (hz < 70)
    masks = [(hz >= a) & (hz < b) for a, b in ((11, 30), (30, 49), (49, 70))]
    threshold = spectral_object2d_noise(z, step, cfg)
    votes = np.zeros_like(z)
    widths = np.zeros_like(z)
    lefts = np.zeros_like(z)
    rights = np.zeros_like(z)
    radius = max(2, round(cfg.prominence_radius_s / step))

    for k in np.flatnonzero(valid):
        peaks, props = find_peaks(
            z[k],
            prominence=threshold[k],
            wlen=2 * radius + 1,
            width=(cfg.min_width_s / step, cfg.max_width_s / step),
        )
        keep = (props["left_bases"] > 0) & (props["right_bases"] < z.shape[1] - 1)
        peaks = peaks[keep]
        votes[k, peaks] = props["prominences"][keep]
        widths[k, peaks] = props["widths"][keep] * step
        lefts[k, peaks] = props["left_ips"][keep]
        rights[k, peaks] = props["right_ips"][keep]
    tolerance = max(1, round(cfg.peak_tolerance_s / step))
    nearby = maximum_filter1d(votes, 2 * tolerance + 1, axis=1, mode="constant")
    coverage = (nearby[valid] > 0).mean(axis=0)

    kernel = 1 - np.abs(np.arange(-tolerance, tolerance + 1)) / (tolerance + 1)
    strength = fftconvolve((votes > 0).astype(float), kernel[None, :], mode="same", axes=1)
    strength = np.minimum(strength, 1.0)[valid].mean(axis=0)
    peaks, _ = find_peaks(
        strength,
        height=cfg.min_coherent_coverage * 0.55,
        distance=max(1, round(cfg.candidate_distance_s / step)),
    )
    output = []
    for j in peaks:
        supported = (nearby[:, j] > 0) & valid
        frequencies = hz[supported]
        if not len(frequencies):
            continue
        span = float(frequencies[-1] - frequencies[0])
        band_coverages = tuple(float(supported[m].mean()) for m in masks)
        band_count = sum(value >= cfg.min_band_coverage for value in band_coverages)
        if (
            coverage[j] < cfg.min_coherent_coverage
            or span < cfg.min_frequency_span_hz
            or band_count < 2
        ):
            continue
        ks = np.flatnonzero(supported)
        start, stop = max(0, j - tolerance), min(z.shape[1], j + tolerance + 1)
        tips = start + np.argmax(votes[ks, start:stop], axis=1)

        if np.percentile(tips, 80) - np.percentile(tips, 20) > max(
            1, round(cfg.peak_tolerance_s / step)
        ):
            continue
        pos = int(round(float(np.median(tips))))
        output.append(
            dict(
                index=pos,
                spectral_object_span_hz=span,
                spectral_object_coverage=float(coverage[j]),
                spectral_object_tip=float(coverage[j]),
                spectral_object_band_coverages=band_coverages,
                spectral_object_score=float(np.median(votes[ks, tips])),
                spectral_object_threshold_db=float(np.median(threshold[ks, tips])),
                spectral_object_width_s=float(np.median(widths[ks, tips])),
                left_index=float(np.median(lefts[ks, tips])),
                right_index=float(np.median(rights[ks, tips])),
            )
        )
    chosen = []
    for item in sorted(
        output, key=lambda x: (-x["spectral_object_tip"], -x["spectral_object_score"])
    ):
        if all(
            abs(item["index"] - old["index"]) * step >= cfg.candidate_distance_s for old in chosen
        ):
            chosen.append(item)
    return sorted(chosen, key=lambda x: x["index"])


def spectral_object2d_pair_support(image, j, q, step, cfg):
    if j == q:
        return 0.0
    hz = 7.0 + 2.0 * np.arange(image.shape[0])
    valid = (hz >= 11) & (hz < 70)
    a, b = sorted((j, q))
    guard = max(1, round(0.25 / step))
    if b - a <= 2 * guard:
        return 0.0
    valley = image[:, a + guard : b - guard + 1].min(axis=1)

    relief = np.minimum(image[:, j], image[:, q]) - valley
    return float((relief[valid] >= cfg.min_prominence_db).mean())


def spectral_object2d_pooled_shape(image, mask, left, right, cfg):
    ids = np.flatnonzero(mask)
    middle = len(ids) // 2
    shapes, scores = [], []
    for rows in (ids[: middle - 1], ids[middle + 1 :]):
        curve = np.median(image[rows, left : right + 1], axis=0)
        tip = int(np.argmax(curve))
        if tip < 2 or tip > len(curve) - 3:
            return 0.0
        if curve[tip] - max(curve[0], curve[-1]) < cfg.shape_min_prominence_db:
            return 0.0
        grid = np.arange(len(curve))
        rise = tri_corr(grid[: tip + 1], curve[: tip + 1])
        fall = -tri_corr(grid[tip:], curve[tip:])
        if min(rise, fall) < 0.65:
            return 0.0
        local = curve - np.linspace(curve[0], curve[-1], len(curve))
        tent = np.interp(grid, [0, tip, len(curve) - 1], [0.0, 1.0, 0.0])
        shapes.append(local)
        scores.append(tri_corr(local, tent))
    return float(min(*scores, tri_corr(shapes[0], shapes[1])))


def spectral_object2d_shape_proposals(image, step, cfg, remove_slope=False):
    z = np.asarray(image, dtype=float)
    if z.ndim != 2 or z.shape[1] < 30:
        return []
    hz = 7.0 + 2.0 * np.arange(z.shape[0])
    valid = (hz >= 7) & (hz < 70)
    threshold = np.maximum(
        cfg.shape_min_prominence_db,
        cfg.shape_noise_fraction * spectral_object2d_noise(z, step, cfg, remove_slope=remove_slope),
    )
    radius = max(3, round(cfg.prominence_radius_s / step))
    tolerance = max(1, round(cfg.peak_tolerance_s / step))
    from dataclasses import replace
    from scipy.signal import peak_widths

    noise_cfg = replace(
        cfg, min_prominence_db=cfg.shape_min_prominence_db, noise_factor=cfg.shape_band_noise_factor
    )
    proposals = []

    for lo, hi in ((7, 29), (19, 43), (35, 59), (49, 71), (11, 69)):
        mask = (hz >= lo) & (hz < hi)
        profile = np.median(z[mask], axis=0)
        band_threshold = spectral_object2d_noise(
            profile[None, :], step, noise_cfg, remove_slope=remove_slope
        )[0]
        if remove_slope:
            band_threshold = np.maximum(band_threshold, cfg.local_shape_min_prominence_db)
        peaks, props = find_peaks(
            profile,
            prominence=band_threshold,
            width=(cfg.min_width_s / step, cfg.max_width_s / step),
            wlen=2 * radius + 1,
        )

        contour = peak_widths(
            profile,
            peaks,
            rel_height=0.85,
            prominence_data=(props["prominences"], props["left_bases"], props["right_bases"]),
        )
        for n, p in enumerate(peaks):
            left = int(np.floor(contour[2][n]))
            right = int(np.ceil(contour[3][n]))
            if n > 0:
                previous = int(peaks[n - 1])
                left = max(left, previous + int(np.argmin(profile[previous : p + 1])))
            if n + 1 < len(peaks):
                following = int(peaks[n + 1])
                right = min(right, p + int(np.argmin(profile[p : following + 1])))
            if left == 0 or right == z.shape[1] - 1:
                continue
            if remove_slope:

                minimum_side = max(2, int(np.ceil(0.4 / step - 1e-9)))
                if min(p - left, right - p) < minimum_side:
                    continue
                pooled_score = spectral_object2d_pooled_shape(z, mask, left, right, cfg)
                if pooled_score < 0.75:
                    continue

                tips = left + np.argmax(z[:, left : right + 1], axis=1)
            else:
                if min(p - left, right - p) * step < 0.4:
                    continue
                tips = np.argmax(
                    z[:, max(left, p - tolerance) : min(right, p + tolerance) + 1], axis=1
                )
                tips += max(left, p - tolerance)
                pooled_score = float("nan")
            amplitudes = np.zeros(z.shape[0])
            scores = np.zeros(z.shape[0])
            support = np.zeros(z.shape[0], dtype=bool)
            grid = np.arange(left, right + 1)
            for k in np.flatnonzero(mask if remove_slope else valid):
                tip = int(tips[k])
                if min(tip - left, right - tip) < 2:
                    continue
                raw = z[k, left : right + 1]
                amplitude = float(z[k, tip] - max(raw[0], raw[-1]))
                if amplitude < threshold[k, tip]:
                    continue

                rise = tri_corr(grid[: tip - left + 1], raw[: tip - left + 1])
                fall = -tri_corr(grid[tip - left :], raw[tip - left :])
                local = raw - np.linspace(raw[0], raw[-1], len(raw))
                tent = np.interp(grid, [left, tip, right], [0.0, 1.0, 0.0])
                shape = tri_corr(local, tent)
                shape_limit = 0.50 if remove_slope else cfg.shape_min_correlation
                side_limit = 0.40 if remove_slope else 0.65
                if shape >= shape_limit and min(rise, fall) >= side_limit:
                    support[k] = True
                    amplitudes[k] = amplitude
                    scores[k] = shape
            minimum_bins = 6 if remove_slope else 8
            if support.sum() < minimum_bins:
                continue

            if (
                np.max(np.convolve(support.astype(int), np.ones(minimum_bins), mode="valid"))
                < minimum_bins - 1
            ):
                continue

            effective_hz = 2.0 * amplitudes.sum() ** 2 / max(float(amplitudes @ amplitudes), 1e-12)
            minimum_bandwidth = (
                cfg.local_shape_min_bandwidth_hz if remove_slope else cfg.shape_min_bandwidth_hz
            )
            if effective_hz < minimum_bandwidth:
                continue
            if np.percentile(tips[support], 80) - np.percentile(tips[support], 20) > 2 * tolerance:
                continue
            pos = int(round(float(np.median(tips[support]))))
            proposals.append(
                dict(
                    index=pos,
                    left_index=left,
                    right_index=right,
                    spectral_object_shape_score=float(np.median(scores[support])),
                    spectral_object_pooled_shape=float(pooled_score),
                    spectral_object_effective_bandwidth_hz=float(effective_hz),
                    spectral_object_score=float(np.median(amplitudes[support])),
                    spectral_object_threshold_db=float(
                        np.median(threshold[support, tips[support]])
                    ),
                    spectral_object_coverage=float(support[valid].mean()),
                    spectral_object_tip=float(support[valid].mean()),
                    spectral_object_width_s=float(props["widths"][n] * step),
                    support=support,
                    tips=tips,
                    amplitudes=amplitudes,
                )
            )
    chosen = []
    for item in sorted(
        proposals,
        key=lambda row: (
            -row["spectral_object_shape_score"],
            -row["spectral_object_effective_bandwidth_hz"],
        ),
    ):
        if all(
            abs(item["index"] - old["index"]) * step >= cfg.candidate_distance_s for old in chosen
        ):
            chosen.append(item)
    return sorted(chosen, key=lambda row: row["index"])


def spectral_object2d_shape_review(
    f, t, activity, broadband, residual, time, image, accepted, cfg, remove_slope=False
):
    step = float(np.median(np.diff(time)))
    proposals = spectral_object2d_shape_proposals(image, step, cfg, remove_slope=remove_slope)
    selected, checked = [], []
    existing = list(accepted)
    for item in sorted(proposals, key=lambda row: -row["spectral_object_score"]):
        pos = float(time[item["index"]])
        nearest = min((abs(pos - row["peak_s"]) for row in existing), default=float("inf"))
        reason = "ok"
        renewal = float("nan")
        if nearest < cfg.min_separation_s:
            reason = "spectral_shape_duplicate"
        else:
            fractions = []
            for side in (-1, 1):
                neighbours = [
                    row for row in existing if 0 < side * (row["peak_s"] - pos) <= cfg.near_max_s
                ]
                if not neighbours:
                    continue
                neighbour = min(neighbours, key=lambda row: abs(row["peak_s"] - pos))
                q = int(np.argmin(abs(time - neighbour["peak_s"])))
                renewed = []
                for k in np.flatnonzero(item["support"]):
                    tip = int(item["tips"][k])
                    a, b = sorted((tip, q))
                    if b - a < 3:
                        renewed.append(False)
                        continue
                    valley = float(image[k, a + 1 : b].min())
                    rebound = float(image[k, tip] - valley)
                    renewed.append(
                        rebound >= max(cfg.shape_min_prominence_db, 0.35 * item["amplitudes"][k])
                    )
                fractions.append(float(np.mean(renewed)))
            if fractions:
                renewal = min(fractions)
                if renewal < 0.65:
                    reason = "spectral_shape_no_independent_rebound"
        p = int(np.argmin(abs(t - pos)))
        feat = v5.features(f, t, residual, broadband, p)
        if (
            remove_slope
            and reason == "ok"
            and feat["spectral_coverage"] < cfg.local_shape_min_coverage
        ):
            reason = "spectral_shape_weak_original_support"
        row = dict(
            region=0,
            peak_s=pos,
            start_s=float(time[item["left_index"]]),
            end_s=float(time[item["right_index"]]),
            score=float(activity[p]),
            broadband_score=float(broadband[p]),
            fusion_stage="object2d",
            selection_path="spectral_fusion_object2d",
            candidate_origin=(
                "spectral_triangle_local_noise" if remove_slope else "normalized_spectral_triangle"
            ),
            spectral_object_acceptance="normalized_shape_and_rebound",
            nearest_accepted_distance_s=float(nearest),
            spectral_object_pair_coverage=renewal,
            **{
                k: v
                for k, v in item.items()
                if k not in ("index", "left_index", "right_index", "support", "tips", "amplitudes")
            },
            **{k: v for k, v in feat.items() if k != "reason"},
            reason=reason,
        )
        checked.append(row)
        if reason == "ok":
            selected.append(row)
            existing.append(row)
    return selected, checked


def spectral_object2d_review(
    f,
    t,
    activity,
    broadband,
    residual,
    baseline,
    additions,
    cfg: SpectralObject2DSettings | None = None,
):
    cfg = cfg or SpectralObject2DSettings()
    if len(t) < 30:
        return [], []
    time, probe = spectral_object2d_image(f, t, residual)
    step = float(np.median(np.diff(time)))
    proposals = spectral_object2d_proposals(probe, step, cfg)
    accepted = list(baseline) + list(additions)
    selected, checked = [], []
    context = None
    context_built = False
    for item in sorted(
        proposals, key=lambda r: (-r["spectral_object_tip"], -r["spectral_object_score"])
    ):
        j = item["index"]
        p = int(np.argmin(abs(t - time[j])))
        position = float(t[p])
        near = [e for e in accepted if abs(position - float(e["peak_s"])) <= cfg.near_max_s]
        nearest = min((abs(position - float(e["peak_s"])) for e in accepted), default=float("inf"))
        feat = v5.features(f, t, residual, broadband, p)
        strong = (
            item["spectral_object_coverage"] >= cfg.min_strong_coverage
            and item["spectral_object_score"] >= cfg.min_strong_prominence_db
        )
        reason, path = "ok", "local_spectral_prominence"
        gain = flexible = float("nan")
        pair_support = float("nan")
        if nearest < cfg.min_separation_s:
            reason = "spectral_object_duplicate"
        elif near:

            neighbours = []
            for side in (-1, 1):
                on_side = [e for e in near if side * (e["peak_s"] - position) > 0]
                if on_side:
                    neighbours.append(min(on_side, key=lambda e: abs(e["peak_s"] - position)))
            pair_support = min(
                spectral_object2d_pair_support(
                    probe, j, int(np.argmin(abs(time - e["peak_s"]))), step, cfg
                )
                for e in neighbours
            )
            if strong and pair_support >= cfg.min_pair_coverage:
                path = "independent_spectral_valleys"
            else:
                if not context_built:
                    context = _review_context(f, t, residual, baseline, additions)
                    context_built = True
                if context is None:
                    reason = "spectral_object_no_independent_valley_or_template"
                else:
                    metrics = _review_measures(
                        context, f, t, residual, position, [e["peak_s"] for e in accepted]
                    )
                    gain = float(metrics["two_source_gain"])
                    flexible = float(metrics["flexible_gain"])
                    path = "two_source_fit"
                    if not (gain >= cfg.min_near_gain and flexible >= cfg.min_near_flexible_gain):
                        reason = "spectral_object_not_independent_two_source_fit"
        row = dict(
            region=0,
            peak_s=position,
            start_s=float(np.interp(item["left_index"], np.arange(len(time)), time)),
            end_s=float(np.interp(item["right_index"], np.arange(len(time)), time)),
            score=float(activity[p]),
            broadband_score=float(broadband[p]),
            fusion_stage="object2d",
            selection_path="spectral_fusion_object2d",
            candidate_origin="independent_2d_spectral_object",
            spectral_object_acceptance=path,
            nearest_accepted_distance_s=float(nearest),
            spectral_object_pair_coverage=pair_support,
            spectral_object_two_source_gain=gain,
            spectral_object_flexible_gain=flexible,
            **{k: v for k, v in item.items() if k not in ("index", "left_index", "right_index")},
            **{k: v for k, v in feat.items() if k != "reason"},
            reason=reason,
        )
        checked.append(row)
        if reason == "ok":
            selected.append(row)
            accepted.append(row)
    weak, weak_checked = spectral_object2d_shape_review(
        f, t, activity, broadband, residual, time, probe, accepted, cfg
    )
    selected.extend(weak)
    checked.extend(weak_checked)
    local, local_checked = spectral_object2d_shape_review(
        f, t, activity, broadband, residual, time, probe, accepted + weak, cfg, remove_slope=True
    )
    selected.extend(local)
    checked.extend(local_checked)
    return sorted(selected, key=lambda row: row["peak_s"]), checked


@dataclass(frozen=True)
class HighFrequencyReviewSettings:
    low_hz: tuple[float, float] = (12.0, 35.0)
    high_hz: tuple[float, float] = (38.0, 78.0)
    smooth_time_s: float = 0.20
    smooth_frequency_hz: float = 1.6
    background_from_s: float = 2.8
    background_to_s: float = 6.5
    local_half_s: float = 2.7
    peak_tolerance_s: float = 0.70
    min_excess_db: float = 2.1
    high_min_coverage: float = 0.27
    high_min_run_hz: float = 7.0
    high_min_relief_db: float = 0.70
    high_min_shape: float = 0.42
    low_min_coverage: float = 0.43
    low_min_run_hz: float = 9.0
    low_min_excess_db: float = 2.0
    low_min_relief_db: float = 1.45
    low_min_shape: float = 0.78
    min_duration_s: float = 0.55
    max_duration_s: float = 5.5


HIGH_FREQUENCY_REVIEW_ENABLED = True


def hf_review_image(f, t, residual, cfg: HighFrequencyReviewSettings | None = None):
    from scipy.ndimage import gaussian_filter

    cfg = cfg or HighFrequencyReviewSettings()
    f = np.asarray(f, dtype=float)
    t = np.asarray(t, dtype=float)
    z = np.asarray(residual, dtype=float)
    if len(f) < 3 or len(t) < 6 or z.shape != (len(f), len(t)):
        raise ValueError("Residual spectrogram shape does not match frequency/time axes")
    df = float(np.median(np.diff(f)))
    dt = float(np.median(np.diff(t)))
    if not (df > 0 and dt > 0 and np.isfinite(z).all()):
        raise ValueError("Review needs finite values and strictly increasing axes")
    return gaussian_filter(
        z,
        sigma=(max(0.5, cfg.smooth_frequency_hz / df), max(0.5, cfg.smooth_time_s / dt)),
        mode="nearest",
    )


def _hf_longest_run(mask, df):
    from scipy.ndimage import binary_closing

    mask = np.asarray(mask, dtype=bool)
    if len(mask) < 4:
        return 0.0

    joined = binary_closing(mask, structure=np.ones(3, dtype=bool))
    padded = np.r_[False, joined, False]
    changes = np.flatnonzero(np.diff(padded.astype(np.int8)))
    if len(changes) == 0:
        return 0.0
    return float(np.max(changes[1::2] - changes[::2]) * df)


def _hf_band_evidence(f, t, image, bg, centre, cfg, lo_hz, hi_hz, excess_db):
    select = (f >= lo_hz) & (f <= hi_hz)
    empty = dict(
        coverage=0.0,
        longest_run_hz=0.0,
        relief_db=0.0,
        shape=0.0,
        duration_s=0.0,
        tip_s=float(t[centre]),
        tip_offset_s=float("inf"),
        strength_db=0.0,
        valid=False,
    )
    if select.sum() < 10:
        return empty
    dt = float(np.median(np.diff(t)))
    df = float(np.median(np.diff(f)))
    excess = image[select] - bg[select, None]
    local = np.flatnonzero(np.abs(t - t[centre]) <= cfg.local_half_s)
    nearby = np.flatnonzero(np.abs(t - t[centre]) <= cfg.peak_tolerance_s)
    if len(local) < 11 or len(nearby) < 3:
        return empty

    profile = np.mean(np.clip(excess, 0, 8.0), axis=0)

    apexes, _ = find_peaks(profile, prominence=0.32, distance=max(1, round(0.25 / dt)))
    apexes = [int(p) for p in apexes if abs(t[p] - t[centre]) <= cfg.peak_tolerance_s]
    if not apexes:
        return empty
    j = min(apexes, key=lambda p: (abs(t[p] - t[centre]), -profile[p]))
    active = excess[:, j] >= excess_db
    coverage = float(active.mean())
    longest_run = _hf_longest_run(active, df)
    strength = float(np.median(excess[active, j])) if active.any() else 0.0
    left = local[local < j]
    right = local[local > j]
    if len(left) < 3 or len(right) < 3:
        return dict(
            empty,
            coverage=coverage,
            longest_run_hz=longest_run,
            strength_db=strength,
            tip_s=float(t[j]),
        )

    l = int(left[np.argmin(profile[left])])
    r = int(right[np.argmin(profile[right])])
    summit = float(profile[j])
    relief = float(min(summit - profile[l], summit - profile[r]))

    if l < j < r and r - l >= 4:
        section = profile[l : r + 1]
        baseline = np.interp(np.arange(l, r + 1), (l, r), (profile[l], profile[r]))
        footprint = np.maximum(section - baseline, 0.0)
        template = np.interp(np.arange(l, r + 1), (l, j, r), (0.0, 1.0, 0.0))
        shape = max(0.0, tri_corr(footprint, template))
    else:
        shape = 0.0

    floor = summit - 0.5 * max(relief, 0.0)
    a = j
    b = j
    while a > l and profile[a - 1] >= floor:
        a -= 1
    while b < r and profile[b + 1] >= floor:
        b += 1
    duration = float((b - a) * dt)

    near_j = np.abs(t - t[j]) <= 0.28
    footprint_persistence = (
        float(np.mean((excess[:, near_j] >= excess_db).mean(axis=1) >= 0.35))
        if near_j.any()
        else 0.0
    )
    valid = (
        cfg.min_duration_s <= duration <= cfg.max_duration_s
        and footprint_persistence >= 0.65 * coverage
    )
    return dict(
        coverage=coverage,
        longest_run_hz=longest_run,
        relief_db=relief,
        shape=shape,
        duration_s=duration,
        tip_s=float(t[j]),
        tip_offset_s=float(abs(t[j] - t[centre])),
        strength_db=strength,
        persistence=footprint_persistence,
        valid=bool(valid),
    )


def hf_review_features(f, t, image, peak_s, cfg: HighFrequencyReviewSettings | None = None):
    cfg = cfg or HighFrequencyReviewSettings()
    f = np.asarray(f, dtype=float)
    t = np.asarray(t, dtype=float)
    image = np.asarray(image, dtype=float)
    centre = int(np.argmin(abs(t - peak_s)))
    exterior = (abs(t - peak_s) >= cfg.background_from_s) & (abs(t - peak_s) <= cfg.background_to_s)
    if exterior.sum() < 12 or abs(t[centre] - peak_s) > cfg.peak_tolerance_s:
        return dict(hf_valid=False, hf_reason="insufficient_context")

    background = np.percentile(image[:, exterior], 25, axis=1)
    high = _hf_band_evidence(f, t, image, background, centre, cfg, *cfg.high_hz, cfg.min_excess_db)
    low = _hf_band_evidence(
        f, t, image, background, centre, cfg, *cfg.low_hz, cfg.low_min_excess_db
    )
    high_ok = (
        high["valid"]
        and high["coverage"] >= cfg.high_min_coverage
        and high["longest_run_hz"] >= cfg.high_min_run_hz
        and high["relief_db"] >= cfg.high_min_relief_db
        and high["shape"] >= cfg.high_min_shape
    )
    low_ok = (
        low["valid"]
        and low["coverage"] >= cfg.low_min_coverage
        and low["longest_run_hz"] >= cfg.low_min_run_hz
        and low["relief_db"] >= cfg.low_min_relief_db
        and low["shape"] >= cfg.low_min_shape
    )
    reason = (
        "high_frequency_plume"
        if high_ok
        else (
            "compact_low_frequency_plume"
            if low_ok
            else (
                "no_spectral_plume"
                if max(high["coverage"], low["coverage"]) < 0.10
                else "no_coherent_spectral_apex"
            )
        )
    )
    out = dict(
        hf_valid=bool(high_ok or low_ok),
        hf_reason=reason,
        hf_confirmation="high" if high_ok else ("low" if low_ok else "none"),
    )
    for prefix, row in (("hf_high_", high), ("hf_low_", low)):
        for key, value in row.items():
            out[prefix + key] = value
    return out


def _hf_close_pair_evidence(f, t, image, candidate_times, neighbour_times):
    dt = float(np.median(np.diff(t)))
    prominence_db = 2.5
    bands = []
    for low in range(14, 86, 12):
        mask = (f >= low) & (f < low + 12)
        if mask.sum() < 4:
            bands.append((None, np.empty(0, dtype=int)))
            continue
        profile = np.median(image[mask], axis=0)
        peaks, _ = find_peaks(
            profile,
            prominence=prominence_db,
            width=(0.45 / dt, 2.5 / dt),
            wlen=max(3, 2 * round(1.6 / dt) + 1),
        )
        bands.append((profile, peaks))

    def tips_at(at):
        tips = []
        for _, peaks in bands:
            near = peaks[abs(t[peaks] - at) <= 0.4 + 1e-9]
            tips.append(int(near[np.argmin(abs(t[near] - at))]) if near.size else -1)
        return tips

    times = np.array(sorted(set(neighbour_times)))
    tips = {at: tips_at(at) for at in times}
    confirmed = {}
    for at in candidate_times:
        current = tips[at]
        distance = abs(times - at)
        nearby = times[(distance >= 0.8 - 1e-9) & (distance <= 3.1 + 1e-9)]
        for start in range(len(bands) - 2):
            core = current[start : start + 3]
            if min(core) < 0 or np.ptp(t[core]) > 0.35:
                continue
            for neighbour in nearby[np.argsort(abs(nearby - at))]:
                separated = 0
                for k in range(start, start + 3):
                    p, q = current[k], tips[neighbour][k]
                    if q < 0 or (q - p) * (neighbour - at) <= 0 or abs(t[q] - t[p]) < 0.6:
                        continue
                    profile = bands[k][0]
                    left, right = sorted((p, q))
                    drop = min(profile[p], profile[q]) - profile[left : right + 1].min()
                    if drop >= prominence_db:
                        separated += 1
                if separated >= 2:
                    confirmed[at] = dict(
                        hf_close_neighbour_s=float(neighbour),
                        hf_close_band_from_hz=14 + 12 * start,
                        hf_close_band_to_hz=50 + 12 * start,
                        hf_close_separated_bands=separated,
                        hf_close_tip_spread_s=float(np.ptp(t[core])),
                    )
                    break
            if at in confirmed:
                break
    return confirmed


def hf_review_additions(
    f, t, residual, additions, cfg: HighFrequencyReviewSettings | None = None, *, baseline=()
):
    if not additions:
        return [], []
    cfg = cfg or HighFrequencyReviewSettings()
    image = hf_review_image(f, t, residual, cfg)
    kept, removed = [], []
    for event in additions:
        feats = hf_review_features(f, t, image, float(event["peak_s"]), cfg)
        row = {**event, **feats}
        if feats["hf_valid"]:
            kept.append(row)
        else:
            row["hf_original_reason"] = event.get("reason", "ok")
            row["reason"] = "hf_" + feats["hf_reason"]
            removed.append(row)
    if not removed:
        return kept, removed
    witnesses = [float(event["peak_s"]) for event in [*additions, *baseline]]
    close = _hf_close_pair_evidence(
        np.asarray(f), np.asarray(t), image, [float(row["peak_s"]) for row in removed], witnesses
    )
    rejected = []
    for row in removed:
        evidence = close.get(float(row["peak_s"]))
        if evidence is None:
            rejected.append(row)
            continue
        row.update(
            evidence,
            hf_base_reason=row["hf_reason"],
            hf_valid=True,
            hf_reason="separated_close_spectral_peaks",
            hf_confirmation="close_pair",
            reason=row.pop("hf_original_reason"),
        )
        kept.append(row)
    return sorted(kept, key=lambda row: row["peak_s"]), rejected


def _record_proposals(rows, checks, stage, *, check_stage="proposal"):
    for row in rows:
        row["fusion_stage"] = stage
        row["candidate_id"] = f"fusion-{len(checks) + 1:06d}"
        checks.append(dict(row, check_stage=check_stage))


def _record_checks(rows, checks, stage):
    checks.extend(dict(row, check_stage=stage) for row in rows)


def detect(f, t, bands, activity, broadband, residual, baseline, *, object2d=True):
    v2_added, v2_checked, _ = v2_rescue_candidates(
        f, t, activity, broadband, residual, baseline, bands
    )
    v3_added, v3_checked, _ = v3_rescue_candidates(
        f, t, activity, broadband, residual, baseline + v2_added, bands
    )
    v4_added, v4_checked, similarity = v4_rescue_candidates(
        f, t, activity, broadband, residual, bands, baseline, baseline + v2_added + v3_added
    )

    checks = []
    for stage, rows in [("v2", v2_checked), ("v3", v3_checked), ("v4", v4_checked)]:
        _record_proposals(rows, checks, stage)

    accepted = [*baseline]
    additions = []
    for stage, rows in [("v2", v2_added), ("v3", v3_added), ("v4", v4_added)]:
        for event in sorted(rows, key=lambda x: x["peak_s"]):
            if any(abs(event["peak_s"] - prior["peak_s"]) < 0.60 for prior in accepted):
                _record_checks([dict(event, reason="fusion_duplicate")], checks, "merge")
                continue
            item = dict(event, selection_path="spectral_fusion_" + stage)
            additions.append(item)
            accepted.append(item)

    context = _review_context(f, t, residual, baseline, additions)
    additions, removed = _review_additions(context, f, t, activity, residual, baseline, additions)
    _record_checks(removed, checks, "tail_review")
    rescued = _review_close_pairs(context, f, t, activity, broadband, residual, baseline, additions)
    _record_proposals(rescued, checks, "v4", check_stage="close_pair_proposal")
    additions.extend(rescued)

    triangles, triangle_checked = triangle_2d_review(
        f, t, activity, broadband, residual, baseline, additions
    )
    _record_proposals(triangle_checked, checks, "triangle2d")
    additions.extend(triangles)

    object_checked = []
    if object2d:
        objects, object_checked = spectral_object2d_review(
            f, t, activity, broadband, residual, baseline, additions
        )
        _record_proposals(object_checked, checks, "object2d")
        additions.extend(objects)

    hf_rejected = []
    if HIGH_FREQUENCY_REVIEW_ENABLED:
        additions, hf_rejected = hf_review_additions(f, t, residual, additions, baseline=baseline)
        _record_checks(additions, checks, "hf_review")
        _record_checks(hf_rejected, checks, "hf_review")

    if hf_rejected and object_checked:
        rejected_peaks = np.asarray([row["peak_s"] for row in hf_rejected])
        separation = SpectralObject2DSettings().min_separation_s
        duplicate_reasons = {"spectral_object_duplicate", "spectral_shape_duplicate"}
        retry_peaks = {
            row["peak_s"]
            for row in object_checked
            if row.get("reason") in duplicate_reasons
            and np.any(abs(rejected_peaks - row["peak_s"]) < separation)
        }
        if retry_peaks:
            retry, retry_checked = spectral_object2d_review(
                f, t, activity, broadband, residual, baseline, additions
            )
            retry = [row for row in retry if row["peak_s"] in retry_peaks]
            relevant_checks = [row for row in retry_checked if row["peak_s"] in retry_peaks]
            _record_proposals(relevant_checks, checks, "object2d", check_stage="retry_proposal")
            recovered, rejected_again = hf_review_additions(f, t, residual, retry)
            _record_checks(recovered, checks, "retry_hf_review")
            _record_checks(rejected_again, checks, "retry_hf_review")
            additions.extend(recovered)

    return sorted(additions, key=lambda x: x["peak_s"]), checks, similarity


def analyze(signals, rate, *, object2d=True):
    f, t, power = v5.compute_spectrum(signals, rate)
    bands, activity, broadband, joint, residual, power_db = v5.compute_curves(f, t, power)
    original, v5_rejected, _, _ = v5.detect(f, t, activity, broadband, joint, residual)
    added, checked, novelty = detect(
        f, t, bands, activity, broadband, residual, original, object2d=object2d
    )
    return dict(
        f=f,
        t=t,
        power_db=power_db,
        residual=residual,
        bands=bands,
        activity=activity,
        broadband=broadband,
        novelty=novelty,
        original=original,
        added=added,
        checked=checked,
        v5_rejected=v5_rejected,
    )
