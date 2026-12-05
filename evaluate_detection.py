"""Reproduce the detector comparison against manual station-level marks."""

import argparse
import csv
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
MICROSECOND = timedelta(microseconds=1)
TOLERANCES_US = (500_000, 1_000_000, 2_000_000)
SHIFTS_S = (-90, -60, -30, 30, 60, 90)
MODES = {
    "v5": "v5_csv",
    "fusion": "fusion_csv",
    "fusion_no_object2d": "fusion_no_object2d_csv",
}
BRANCHES = ("v5", "v2", "v3", "v4", "triangle2d", "object2d")


def utc_us(value):
    stamp = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
    if stamp.tzinfo is None or stamp.utcoffset() != timedelta(0):
        raise ValueError(f"Expected an explicit UTC timestamp, got {value!r}")
    return (stamp - EPOCH) // MICROSECOND


def utc_label(value):
    return (EPOCH + value * MICROSECOND).isoformat().replace("+00:00", "Z")


def read_csv(path, required):
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not set(required).issubset(reader.fieldnames or []):
            raise ValueError(f'{path}: expected columns {", ".join(required)}')
        for line, row in enumerate(reader, 2):
            if any(row[key] is None or not row[key].strip() for key in required):
                raise ValueError(f"{path}:{line}: missing required value")
            yield line, row


def read_detections(path, mode, start, end):
    rows = []
    for line, row in read_csv(path, ("peak_utc", "detector")):
        if row["detector"] == "v5":
            branch = "v5"
        elif row["detector"] == "fusion":
            branch = row.get("fusion_stage", "")
            if branch not in BRANCHES[1:]:
                raise ValueError(f"{path}:{line}: unknown Fusion branch {branch!r}")
        else:
            raise ValueError(f'{path}:{line}: unknown detector {row["detector"]!r}')
        if (mode == "v5" and branch != "v5") or (
            mode == "fusion_no_object2d" and branch == "object2d"
        ):
            raise ValueError(f"{path}:{line}: {branch!r} is incompatible with {mode}")
        at = utc_us(row["peak_utc"])
        if start <= at < end:
            rows.append((at, branch, row.get("candidate_id") or f"line-{line}"))
    return sorted(rows, key=lambda row: row[0])


def match_marks(reference, detections, tolerance):
    """Return pairs of indices, maximizing count then minimizing total |error|."""
    if not len(reference) or not len(detections):
        return []
    distance = np.abs(np.asarray(reference)[:, None] - np.asarray(detections)[None, :])
    max_pairs = min(distance.shape)
    # One extra unmatched mark must cost more than all admissible time errors.
    unmatched_cost = max_pairs * tolerance + 1
    n_ref, n_auto = distance.shape
    cost = np.full((n_ref, n_auto + n_ref), unmatched_cost, dtype=np.int64)
    cost[:, :n_auto] = np.where(distance <= tolerance, distance, unmatched_cost + 1)
    left, right = linear_sum_assignment(cost)
    return [(int(i), int(j)) for i, j in zip(left, right) if j < n_auto]


def score(reference, detections, completeness, shifted_matches, errors):
    return dict(
        reference=reference,
        detections=detections,
        matched=len(errors),
        coverage=len(errors) / reference if reference else None,
        precision=len(errors) / detections if completeness and detections else None,
        random_matches=float(np.mean(shifted_matches)),
        random_coverage=float(np.mean(shifted_matches)) / reference if reference else None,
        median_signed_s=float(np.median(errors)) / 1e6 if errors else None,
        median_abs_s=float(np.median(np.abs(errors))) / 1e6 if errors else None,
        p95_abs_s=float(np.percentile(np.abs(errors), 95)) / 1e6 if errors else None,
    )


def evaluate(manifest, references_path):
    reference_by_station = defaultdict(list)
    for _, row in read_csv(references_path, ("station", "peak_utc")):
        reference_by_station[row["station"]].append(utc_us(row["peak_utc"]))

    groups = defaultdict(list)
    station_rows, branch_rows, match_rows = [], [], []
    seen = set()
    required = ("window", "station", "start_utc", "end_utc", "complete_reference", *MODES.values())
    for line, row in read_csv(manifest, required):
        window, station = row["window"], row["station"]
        if (window, station) in seen:
            raise ValueError(f"{manifest}:{line}: duplicate window and station")
        seen.add((window, station))
        start, end = utc_us(row["start_utc"]), utc_us(row["end_utc"])
        if start >= end or row["complete_reference"] not in ("true", "false"):
            raise ValueError(f"{manifest}:{line}: invalid interval or complete_reference")
        complete = row["complete_reference"] == "true"
        reference = sorted(at for at in reference_by_station[station] if start <= at < end)
        duration = end - start

        for mode, source in MODES.items():
            detected = read_detections(manifest.parent / row[source], mode, start, end)
            times = [mark[0] for mark in detected]
            shifted = [
                [start + (at - start + shift * 1_000_000) % duration for at in times]
                for shift in SHIFTS_S
            ]
            branch_for_detection = [mark[1] for mark in detected]
            for tolerance in TOLERANCES_US:
                matched = match_marks(reference, times, tolerance)
                errors = [times[j] - reference[i] for i, j in matched]
                random = [len(match_marks(reference, marks, tolerance)) for marks in shifted]
                key = (window, mode, tolerance / 1e6)
                group = groups[key]
                group.append(
                    (
                        len(reference),
                        len(times),
                        complete,
                        random,
                        errors,
                        branch_for_detection,
                        [branch_for_detection[j] for _, j in matched],
                    )
                )
                info = dict(window=window, mode=mode, tolerance_s=tolerance / 1e6)
                station_rows.append(
                    dict(
                        **info,
                        station=station,
                        **score(len(reference), len(times), complete, random, errors),
                    )
                )
                for i, j in matched:
                    match_rows.append(
                        dict(
                            **info,
                            station=station,
                            reference_utc=utc_label(reference[i]),
                            detection_utc=utc_label(times[j]),
                            error_s=(times[j] - reference[i]) / 1e6,
                            branch=detected[j][1],
                            candidate_id=detected[j][2],
                        )
                    )
    if not seen:
        raise ValueError("The manifest has no station windows")

    summary = []
    for (window, mode, tolerance), group in groups.items():
        total_ref = sum(item[0] for item in group)
        total_auto = sum(item[1] for item in group)
        complete = all(item[2] for item in group)
        random = np.sum([item[3] for item in group], axis=0)
        errors = [error for item in group for error in item[4]]
        info = dict(window=window, mode=mode, tolerance_s=tolerance)
        summary.append(
            dict(
                **info,
                stations=len(group),
                **score(total_ref, total_auto, complete, random, errors),
            )
        )
        for branch in BRANCHES:
            if (mode == "v5" and branch != "v5") or (
                mode == "fusion_no_object2d" and branch == "object2d"
            ):
                continue
            n_auto = sum(item[5].count(branch) for item in group)
            n_match = sum(item[6].count(branch) for item in group)
            branch_rows.append(
                dict(
                    **info,
                    branch=branch,
                    detections=n_auto,
                    matched=n_match,
                    precision=n_match / n_auto if complete and n_auto else None,
                )
            )
    return summary, station_rows, branch_rows, match_rows


def write_csv(path, rows, columns):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("evaluation"))
    args = parser.parse_args()
    try:
        summary, stations, branches, matches = evaluate(args.manifest, args.reference)
        args.output.mkdir(parents=True, exist_ok=True)
        common = ["window", "mode", "tolerance_s"]
        metrics = [
            "reference",
            "detections",
            "matched",
            "coverage",
            "precision",
            "random_matches",
            "random_coverage",
            "median_signed_s",
            "median_abs_s",
            "p95_abs_s",
        ]
        write_csv(args.output / "summary.csv", summary, common + ["stations"] + metrics)
        write_csv(args.output / "stations.csv", stations, common + ["station"] + metrics)
        write_csv(
            args.output / "branches.csv",
            branches,
            common + ["branch", "detections", "matched", "precision"],
        )
        write_csv(
            args.output / "matches.csv",
            matches,
            common
            + ["station", "reference_utc", "detection_utc", "error_s", "branch", "candidate_id"],
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
