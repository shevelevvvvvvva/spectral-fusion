import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks, spectrogram

WINDOW_S = 1.0


HOP_S = 0.1


BACKGROUND_S = 120.0


MAX_HZ = 100.0


MIN_ACTIVITY = 4.5


MIN_BROADBAND = 1.5


MIN_PROMINENCE = 1.8


MIN_PEAK_DISTANCE_S = 1.2


MIN_RELATIVE_PROMINENCE = 0.045


MIN_COVERAGE = 0.23


MIN_LOW_COVERAGE = 0.26


MIN_MID_COVERAGE = 0.12


MIN_MEAN_EXCESS_DB = 2.5


MIN_DURATION_S = 0.6


def compute_spectrum(signals, rate):
    n = round(WINDOW_S * rate)
    overlap = round((WINDOW_S - HOP_S) * rate)
    powers = []
    for signal in signals:
        f, t, p = spectrogram(
            signal - signal.mean(),
            fs=rate,
            window="hann",
            nperseg=n,
            noverlap=overlap,
            detrend=False,
            scaling="density",
            mode="psd",
        )
        powers.append(p)
    return f[f <= MAX_HZ], t, sum(powers)[f <= MAX_HZ]


def robust_z(x):
    median = np.median(x)
    scale = 1.4826 * np.median(np.abs(x - median))
    return (x - median) / max(scale, 1e-12)


def smooth_background(power_db, seconds, hop):
    step = max(1, round(1.0 / hop))
    sparse = power_db[:, ::step]
    width = max(3, round(BACKGROUND_S / (step * hop))) | 1
    baseline = median_filter(sparse, size=(1, width), mode="nearest")
    return np.array([np.interp(seconds, seconds[::step], row) for row in baseline])


def compute_curves(f, t, power):
    hop = float(np.median(np.diff(t)))
    df = f[1] - f[0]
    width = max(3, round(BACKGROUND_S / hop)) | 1
    bands = {}
    for name, lo, hi in [("5-30 Hz", 5, 30), ("20-50 Hz", 20, 50)]:
        mask = (f >= lo) & (f < hi)
        log_energy = 0.5 * np.log(np.maximum(power[mask].sum(axis=0) * df, 1e-30))
        bands[name] = log_energy - median_filter(log_energy, size=width, mode="nearest")

    activity = np.maximum(robust_z(bands["5-30 Hz"]), 0) + np.maximum(
        robust_z(bands["20-50 Hz"]), 0
    )
    activity = gaussian_filter1d(activity, 0.30 / hop)

    power_db = 10 * np.log10(np.maximum(power, 1e-30))
    residual = power_db - smooth_background(power_db, t, hop)
    mask = (f >= 5) & (f <= 70)
    from scipy.ndimage import gaussian_filter1d as smooth

    segment = smooth(residual[mask], 1.0, axis=0)
    excess = np.clip(segment - 3.0, 0, 40)
    coverage = (segment > 3.0).mean(axis=0)
    broadband = smooth(coverage * excess.mean(axis=0), 0.22 / hop)

    joint = np.sqrt(np.maximum(activity, 0) * np.maximum(broadband, 0))
    return bands, activity, broadband, joint, residual, power_db


def active_regions(activity):
    flags = np.pad((activity > 1).astype(np.int8), (1, 1))
    edges = np.diff(flags)
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1))


def features(f, t, residual, broadband, peak):
    near = abs(t - t[peak]) <= 0.8
    profile = np.percentile(residual[:, near], 75, axis=1)
    active = profile > 3.0
    freq_mask = (f >= 5) & (f <= 70)
    low = (f >= 5) & (f < 30)
    mid = (f >= 20) & (f < 50)
    coverage = float(np.mean(active[freq_mask]))
    low_coverage = float(np.mean(active[low]))
    mid_coverage = float(np.mean(active[mid]))
    excess = float(np.mean(np.maximum(profile[freq_mask], 0)))
    selected = f[active & freq_mask]

    support = broadband >= max(0.8, 0.3 * broadband[peak])
    left = peak
    right = peak
    while left > 0 and support[left - 1]:
        left -= 1
    while right + 1 < len(t) and support[right + 1]:
        right += 1
    duration = float(t[right] - t[left])

    valid = (
        coverage >= MIN_COVERAGE
        and low_coverage >= MIN_LOW_COVERAGE
        and mid_coverage >= MIN_MID_COVERAGE
        and excess >= MIN_MEAN_EXCESS_DB
        and duration >= MIN_DURATION_S
    )
    reason = (
        "ok"
        if valid
        else ("short_event" if duration < MIN_DURATION_S else "weak_spectral_structure")
    )
    return dict(
        spectral_coverage=coverage,
        low_band_coverage=low_coverage,
        mid_band_coverage=mid_coverage,
        mean_spectral_excess_db=excess,
        max_active_frequency_hz=float(selected[-1]) if len(selected) else np.nan,
        broadband_duration_s=duration,
        reason=reason,
    )


def detect(f, t, activity, broadband, joint, residual):
    hop = float(np.median(np.diff(t)))
    peaks, properties = find_peaks(
        joint, prominence=MIN_PROMINENCE, distance=max(1, round(MIN_PEAK_DISTANCE_S / hop))
    )
    peaks = peaks[properties["prominences"] >= MIN_RELATIVE_PROMINENCE * joint[peaks]]
    regions = active_regions(activity)
    detected, rejected, region_rows, zoom_regions = [], [], [], []

    for number, (left, right) in enumerate(regions, 1):
        raw = [int(p) for p in peaks if left <= p <= right]
        candidates = [
            p for p in raw if activity[p] >= MIN_ACTIVITY and broadband[p] >= MIN_BROADBAND
        ]
        raw_count = len(raw)

        selected = candidates

        bounds = [left]
        for p, q in zip(selected[:-1], selected[1:]):
            bounds.append(p + int(np.argmin(joint[p : q + 1])))
        bounds.append(right)

        for k, p in enumerate(selected):
            props = features(f, t, residual, broadband, p)
            row = dict(
                region=number,
                start_s=float(t[bounds[k]]),
                peak_s=float(t[p]),
                end_s=float(t[bounds[k + 1]]),
                score=float(activity[p]),
                broadband_score=float(broadband[p]),
                **props,
            )
            (detected if props["reason"] == "ok" else rejected).append(row)

        region_rows.append(
            dict(
                region=number,
                start_s=float(t[left]),
                end_s=float(t[right]),
                raw_peak_count=raw_count,
                gated_peak_count=len(candidates),
                separated_peak_count=len(selected),
                accepted_count=sum(e["region"] == number for e in detected),
            )
        )
        if raw_count >= 2 and len(zoom_regions) < 25:
            zoom_regions.append((number, left, right))

    return detected, rejected, region_rows, zoom_regions


def analyze(signals, rate):
    f, t, power = compute_spectrum(signals, rate)
    bands, activity, broadband, joint, residual, power_db = compute_curves(f, t, power)
    original, rejected, _, _ = detect(f, t, activity, broadband, joint, residual)
    return dict(
        f=f,
        t=t,
        power_db=power_db,
        residual=residual,
        bands=bands,
        activity=activity,
        broadband=broadband,
        original=original,
        v5_rejected=rejected,
    )
