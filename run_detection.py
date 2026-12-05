import argparse
import csv
from pathlib import Path

import numpy as np


def load_signals(data_dir, start=None, duration=None):
    from obspy import read, UTCDateTime

    begin = UTCDateTime(start) if start is not None else None
    end = begin + duration if duration is not None else None
    options = {}
    if begin is not None:
        options["starttime"] = begin
    if end is not None:
        options["endtime"] = end

    traces = []
    for component in ("E", "N", "Z"):
        path = data_dir / f"{component}.miniseed"
        if not path.is_file():
            raise FileNotFoundError(path)
        stream = read(str(path), **options)
        stream.merge(method=0)
        if len(stream) != 1 or np.ma.isMaskedArray(stream[0].data):
            raise ValueError(f"{path.name}: incomplete data")
        traces.append(stream[0])

    rates = {float(trace.stats.sampling_rate) for trace in traces}
    if len(rates) != 1:
        raise ValueError("Different component sampling rates")
    rate = rates.pop()
    common_start = max(trace.stats.starttime for trace in traces)
    common_end = min(trace.stats.endtime for trace in traces)
    tolerance = 0.5 / rate
    if begin is not None and common_start - begin > tolerance:
        raise ValueError("The requested start precedes the available data")
    if end is not None and end - common_end > tolerance:
        raise ValueError("The requested end exceeds the available data")
    begin = common_start if begin is None else begin
    end = common_end if end is None else end
    if end - begin < 2:
        raise ValueError("At least two seconds of three-component data are required")

    signals = []
    for trace in traces:
        trace.trim(begin, end)
        signal = np.asarray(trace.data, dtype=float)
        if not np.isfinite(signal).all():
            raise ValueError("Invalid sample values")
        signals.append(signal)
    if len({len(signal) for signal in signals}) != 1:
        raise ValueError("Different component lengths after trimming")
    actual_start = traces[0].stats.starttime
    if any(abs(trace.stats.starttime - actual_start) > 1e-6 for trace in traces):
        raise ValueError("Component samples are not aligned in time")
    return signals, rate, actual_start


def event_rows(events, detector, start):
    rows = []
    for event in events:
        row = dict(event, detector=detector)
        for field in ("start", "peak", "end"):
            seconds = row.get(f"{field}_s")
            if seconds is not None:
                row[f"{field}_utc"] = (start + float(seconds)).isoformat() + "Z"
        rows.append(row)
    return rows


def collect_candidates(result, start):
    original = event_rows(result["original"], "v5", start)
    v5_rows = original + event_rows(result["v5_rejected"], "v5", start)
    for index, row in enumerate(v5_rows, 1):
        row["candidate_id"] = f"v5-{index:06d}"

    added = event_rows(result.get("added", []), "fusion", start)
    detections = sorted(original + added, key=lambda row: row["peak_s"])
    accepted = {row["candidate_id"]: row for row in detections}
    checks = [dict(row, check_stage="v5_spectral_review") for row in v5_rows]
    checks.extend(event_rows(result.get("checked", []), "fusion", start))

    latest = {row["candidate_id"]: row for row in checks}
    candidates = []
    for candidate_id, row in latest.items():
        final = accepted.get(candidate_id, row)
        candidates.append(
            dict(
                final,
                final_status="accepted" if candidate_id in accepted else "rejected",
                final_reason=final["reason"],
                last_check_stage=row["check_stage"],
            )
        )
    candidates.sort(key=lambda row: (row["peak_s"], row["candidate_id"]))
    return detections, candidates, checks


def save_csv(path, rows, extra_columns=()):
    columns = [
        "candidate_id",
        "detector",
        "fusion_stage",
        "start_s",
        "peak_s",
        "end_s",
        "start_utc",
        "peak_utc",
        "end_utc",
    ]
    columns.extend(extra_columns)
    columns += sorted({key for row in rows for key in row} - set(columns))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Detect vehicle passages with V5 and Spectral Fusion."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Directory containing E.miniseed, N.miniseed and Z.miniseed",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results"), help="Output directory (default: results)"
    )
    parser.add_argument("--method", choices=("fusion", "v5"), default="fusion")
    parser.add_argument(
        "--no-object2d", action="store_true", help="Disable Object2D before the final Fusion review"
    )
    parser.add_argument("--start", help="Interval start in UTC, for example 2023-03-07T08:00:00Z")
    parser.add_argument("--duration", type=float, help="Interval duration in seconds")
    args = parser.parse_args()
    if args.method == "v5" and args.no_object2d:
        parser.error("--no-object2d requires --method fusion")
    if args.duration is not None:
        if args.start is None:
            parser.error("--duration requires --start")
        if not np.isfinite(args.duration) or args.duration <= 0:
            parser.error("--duration must be positive and finite")

    try:
        signals, rate, start = load_signals(args.data_dir, args.start, args.duration)
        if args.method == "fusion":
            import spectral_fusion as algorithm

            result = algorithm.analyze(signals, rate, object2d=not args.no_object2d)
        else:
            import spectral_scan_v5 as algorithm

            result = algorithm.analyze(signals, rate)

        detections, candidates, checks = collect_candidates(result, start)
        args.output.mkdir(parents=True, exist_ok=True)
        save_csv(args.output / "detections.csv", detections)
        save_csv(
            args.output / "candidates.csv",
            candidates,
            ("final_status", "final_reason", "last_check_stage"),
        )
        save_csv(args.output / "candidate_checks.csv", checks, ("check_stage", "reason"))
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f"Error: {error}\n")
    v5_count = len(result["original"])
    print(
        f"V5: {v5_count}; Fusion additions: {len(detections) - v5_count}; total: {len(detections)}"
    )
    print(f"Results: {args.output}")


if __name__ == "__main__":
    main()
