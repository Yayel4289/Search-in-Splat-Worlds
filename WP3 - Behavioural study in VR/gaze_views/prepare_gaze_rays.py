"""Inspect EyeNavGS samples and optionally export rays in logged scene coordinates."""

import argparse
import csv
import math
import sys
from collections import Counter
from pathlib import Path


# EyeNavGS model axes with the viewer's Y-Invert option active.
TRACE_TO_MODEL_AXES = (1, -1, -1)


def quaternion_matrix(x, y, z, w):
    """Convert a unit quaternion in OpenXR order to its rotation matrix."""
    return (
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    )


def vector(row, prefix, axes):
    return tuple(float(row[prefix + axis]) for axis in axes)


def prepare_rays(path, source):
    samples = Counter()
    usable_rays = Counter()
    last_timestamp = {}
    rays = []
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames or []
        time_column = "elapsed_ms" if "elapsed_ms" in fields else "Timestamp"
        explicit_validity = "GazeValid" in fields
        columns = (
            ("GazePos", "XYZ", "GazeQ", "XYZW")
            if source == "gaze"
            else ("Position", "XYZ", "Quaternion", "XYZW")
        )
        origin_prefix, origin_axes, quat_prefix, quat_axes = columns
        required = {"ViewIndex", time_column}
        required.update(origin_prefix + axis for axis in origin_axes)
        required.update(quat_prefix + axis for axis in quat_axes)
        missing = required.difference(fields)
        if missing:
            raise ValueError(f"Colonne mancanti: {', '.join(sorted(missing))}")

        for row in reader:
            try:
                eye = int(row["ViewIndex"])
                timestamp = float(row[time_column])
                if eye not in (0, 1) or not math.isfinite(timestamp):
                    raise ValueError("ViewIndex o timestamp non valido")
                if eye in last_timestamp and timestamp < last_timestamp[eye]:
                    raise ValueError("timestamp decrescente per lo stesso occhio")
                sample_index = samples[eye]
                samples[eye] += 1
                last_timestamp[eye] = timestamp
                quat = vector(row, quat_prefix, quat_axes)
                origin = vector(row, origin_prefix, origin_axes)
                if source == "gaze":
                    valid = (
                        row["GazeValid"].strip().lower() in {"1", "true"}
                        if explicit_validity
                        else not (origin == (0, 0, 0) and quat == (0, 0, 0, 1))
                    )
                    if not valid:
                        continue
                norm = math.hypot(*quat)
                if not norm or not math.isfinite(norm) or not all(map(math.isfinite, origin)):
                    continue
                unit_quat = tuple(component / norm for component in quat)
                direction = tuple(-axis[2] for axis in quaternion_matrix(*unit_quat))
                rays.append((reader.line_num, eye, sample_index, timestamp, source, *origin, *direction))
                usable_rays[eye] += 1
            except (TypeError, ValueError, AttributeError) as error:
                raise ValueError(f"Riga CSV {reader.line_num}: {error}") from error

    return samples, usable_rays, rays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--source", choices=("gaze", "head-proxy"), default="gaze")
    parser.add_argument("--output", type=Path, help="Nuovo file CSV. Senza output esegue solo il controllo.")
    args = parser.parse_args()

    try:
        samples, usable_rays, rays = prepare_rays(args.trace, args.source)
        print(f"{args.trace.name} | sorgente: {args.source}")
        for eye, name in ((0, "sinistro"), (1, "destro")):
            print(f"Occhio {name}: {usable_rays[eye]}/{samples[eye]} raggi utilizzabili")
        if not rays:
            print("Nessun raggio esportabile.")
            return 1
        if args.output:
            with args.output.open("x", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow((
                    "csv_line", "view_index", "eye_sample_index", "timestamp_ms", "source",
                    "origin_x", "origin_y", "origin_z", "direction_x", "direction_y", "direction_z",
                ))
                writer.writerows(rays)
            print(f"Esportati {len(rays)} raggi in {args.output}")
    except (OSError, ValueError, csv.Error) as error:
        print(f"Errore: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
