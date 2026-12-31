"""Calculate WP3 metrics from 2D annotations and EyeNavGS gaze."""

import argparse
import csv
import json
import math
import sys
from bisect import bisect_left, bisect_right
from collections import Counter
from pathlib import Path

if not __package__:
    # Allow direct execution while sharing the EyeNavGS reader with the replay.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gaze_views.fixations import fixation_runs
from gaze_views.prepare_gaze_rays import prepare_rays
from metrics.image_aoi import ImageAOI
from metrics.reports import ATTENTION_FIELDS, TRIAL_FIELDS


def load_trace(path, eye):
    _, _, rays = prepare_rays(path, "gaze")
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        column = "elapsed_ms" if "elapsed_ms" in reader.fieldnames else "Timestamp"
        times = [float(row[column]) for row in reader if int(row["ViewIndex"]) == eye]
    return times, {ray[2]: (tuple(ray[5:8]), tuple(ray[8:11])) for ray in rays if ray[1] == eye}


def entropy(counts):
    total = sum(counts.values())
    return -sum(n / total * math.log2(n / total) for n in counts.values()) if total else None


def aoi_metrics(events):
    labels = [event["aoi"] for event in events]
    transitions = {}
    revisits = 0
    seen = set()
    previous = None
    for event in events:
        label = event["aoi"]
        if previous is None or previous["segment"] != event["segment"]:
            seen = set()
        else:
            origin = previous["aoi"]
            transitions.setdefault(origin, Counter())[label] += 1
            revisits += label != "background" and label != origin and label in seen
        seen.add(label)
        previous = event
    count = sum(sum(row.values()) for row in transitions.values())
    conditional = (
        sum(sum(row.values()) * entropy(row) for row in transitions.values()) / count
        if count else None
    )
    return entropy(Counter(labels)), conditional, revisits


def analyze_trial(trial, scene, times, rays, settings):
    start, end = float(trial["start_ms"]), float(trial["end_ms"])
    response, response_ms = trial.get("response"), trial.get("response_ms")
    present, target = trial["target_present"], trial["target_id"]
    if not (math.isfinite(start) and math.isfinite(end) and start < end):
        raise ValueError("Il trial deve avere start_ms < end_ms e tempi finiti")
    if type(present) is not bool:
        raise ValueError("target_present deve essere true o false")
    outcome, rt = "unavailable", None
    if response in ("present", "absent"):
        if response_ms is None or not start <= float(response_ms) <= end:
            raise ValueError("Il timestamp della risposta deve cadere nel trial")
        end = float(response_ms)
        outcome = {("present", True): "hit", ("absent", True): "miss",
                   ("present", False): "false_alarm", ("absent", False): "correct_rejection"}[
            response, present
        ]
        if outcome in ("hit", "correct_rejection"):
            rt = end - start
    elif response not in (None, "timeout") or response_ms is not None:
        raise ValueError("Usa present, absent, timeout, oppure null e un timestamp coerente")
    elif response == "timeout":
        outcome = "timeout"

    target_annotated = scene.has_target(target)
    if not present and target_annotated:
        raise ValueError("A target-absent scene cannot contain rectangles for the target")
    indices = range(bisect_left(times, start), bisect_right(times, end))
    samples = [(i, times[i], rays[i][1]) for i in indices if i in rays]
    valid_fraction = len(samples) / len(indices) if indices else None
    capture_gap = (max(0.0, times[indices[0]] - start, end - times[indices[-1]])
                   if indices else None)
    gaze_status = "usable"
    if not samples:
        gaze_status = "no_valid_gaze"
    elif capture_gap > settings["max_gap_ms"]:
        gaze_status = "incomplete_window"
    elif valid_fraction < settings["min_valid_fraction"]:
        gaze_status = "low_valid_fraction"
    events, representative_rays = [], []
    for segment, run in fixation_runs(samples, settings["velocity_deg_s"], settings["minimum_ms"],
                                      settings["max_gap_ms"]):
        onset, offset = run[0][1], run[-1][1]
        sample_index, _, _ = min(run, key=lambda row: abs(row[1] - (onset + offset) / 2))
        representative_rays.append(rays[sample_index])
        events.append(dict(
            fixation_index=len(events) + 1, segment=segment,
            onset_ms=onset - start, duration_ms=offset - onset,
        ))

    if gaze_status == "usable":
        labels = scene.classify_rays(representative_rays, target, present)
    else:
        labels = [(None, gaze_status)] * len(events)
    for event, (label, _) in zip(events, labels, strict=True):
        event["aoi"] = label
    classified = [event for event in events if event["aoi"] is not None]
    unknown = len(events) - len(classified)
    hits = [event for event in classified if present and event["aoi"] == target]
    first = hits[0] if hits else None
    before_first = events[:first["fixation_index"] - 1] if first else []
    exact_hit = first if not any(event["aoi"] is None for event in before_first) else None
    ttff = exact_hit["onset_ms"] if exact_hit else None
    status = "observed" if exact_hit else "no_target_fixation"
    if gaze_status != "usable":
        status = gaze_status
    elif not present:
        status = "target_absent"
    elif not target_annotated:
        status = "missing_target_annotation"
    elif not events:
        status = "no_detected_fixations"
    elif unknown and not exact_hit:
        status = "insufficient_annotation_coverage"
    observed_dwell = (sum(event["duration_ms"] for event in hits)
                      if present and target_annotated and gaze_status == "usable" else None)
    dwell = observed_dwell if not unknown else None
    stationary, transition, revisits = (
        aoi_metrics(events) if scene.complete and events and not unknown
        and all(event["aoi"] != "other" for event in events)
        else (None, None, None)
    )
    intervals = [times[b] - times[a] for a, b in zip(indices, indices[1:])]
    observed_span = sum(intervals) if indices else None
    return dict(
        trial_id=trial["trial_id"], participant=trial["participant"], scene=trial["scene"],
        target_id=target, target_present=present, clutter=trial["clutter"], eye=settings["eye"],
        kind=trial["kind"], gaze_status=gaze_status,
        response=response, outcome=outcome, rt_ms=rt, start_ms=start, end_ms=end,
        window_ms=end - start, gaze_rows=len(indices),
        correct=int(outcome in ("hit", "correct_rejection")) if outcome != "unavailable" else None,
        invalid_gaze_rows=len(indices) - len(samples),
        valid_gaze_fraction=valid_fraction,
        effective_hz=len(intervals) * 1000 / observed_span if observed_span else None,
        observed_span_ms=observed_span,
        large_sample_gaps=sum(dt > settings["max_gap_ms"] for dt in intervals),
        fixation_count=len(events), target_fixation_status=status, ttff_ms=ttff,
        observed_first_target_ms=first["onset_ms"] if first else None,
        classified_fixations=len(classified), unclassified_fixations=unknown,
        annotation_coverage_fraction=len(classified) / len(events) if events and gaze_status == "usable" else None,
        unclassified_reasons=dict(Counter(reason for label, reason in labels if label is None)),
        dwell_ms=dwell, observed_target_dwell_ms=observed_dwell,
        fixations_before_target=exact_hit["fixation_index"] - 1 if exact_hit else None,
        verification_ms=rt - ttff if rt is not None and ttff is not None else None,
        stationary_entropy_bits=stationary, transition_entropy_bits=transition, revisits=revisits,
    )


def load_trials(path):
    required = ("trial_id", "participant", "scene", "target_id", "target_present", "clutter",
                "trace", "start_ms", "end_ms", "response", "response_ms")
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        missing = set(required).difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Colonne trials mancanti: {', '.join(sorted(missing))}")
        for row in reader:
            row = {key: value.strip() for key, value in row.items() if isinstance(value, str)}
            condition = row.get("target_present", "").lower()
            if condition not in ("true", "false", "tp", "ta", "1", "0"):
                raise ValueError(f"target_present non valido alla riga {reader.line_num}")
            row["target_present"] = condition in ("true", "tp", "1")
            row["kind"] = row.get("kind") or "experiment"
            row["response"] = row.get("response") or None
            row["response_ms"] = row.get("response_ms") or None
            if (row["kind"] not in ("demo", "experiment") or row.get("clutter") not in ("low", "high")
                    or not all(row.get(key) for key in ("trial_id", "participant", "scene",
                                                        "target_id", "trace"))):
                raise ValueError(f"Identificativi, kind o clutter non validi alla riga {reader.line_num}")
            yield row


def direct_trial(args, catalog):
    scene_id = args.scene or (next(iter(catalog)) if len(catalog) == 1 else None)
    if scene_id not in catalog:
        raise ValueError("Indica il nome della scena nel catalogo con --scene")
    target_id = args.target or catalog[scene_id].get("target")
    if target_id is None:
        raise ValueError("Indica l'ID del target con --target")
    if args.kind == "experiment" and args.start_ms is None:
        raise ValueError("Indica l'inizio reale del trial con --start-ms")
    return dict(
        trial_id=args.gaze.stem, participant=args.participant or args.gaze.stem,
        scene=scene_id, target_id=target_id, target_present=not args.target_absent,
        clutter=args.clutter, start_ms=args.start_ms, end_ms=args.end_ms,
        response=args.response, response_ms=args.response_ms, kind=args.kind, trace=args.gaze,
        layout=args.layout, pose=args.pose,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--gaze", type=Path, help="CSV EyeNavGS per un singolo trial")
    inputs.add_argument("--trials", type=Path, help="Tabella eventi e percorsi per più trial")
    parser.add_argument("--annotation", type=Path, required=True,
                        help="Directory containing native X-AnyLabeling JSON annotations")
    parser.add_argument("--scene-config", type=Path, required=True,
                        help="JSON with the scene PLY, cameras.json and COLMAP calibrations")
    parser.add_argument("--scene", help="ID della scena nel catalogo")
    parser.add_argument("--layout", help="Layout del singolo trial")
    parser.add_argument("--pose", type=int, help="Numero di posa del singolo trial")
    parser.add_argument("--target", help="ID del target")
    parser.add_argument("--target-absent", action="store_true", help="Il singolo trial è target-assente")
    parser.add_argument("--start-ms", type=float, help="Inizio trial sul clock del CSV")
    parser.add_argument("--end-ms", type=float, help="Fine trial sul clock del CSV")
    parser.add_argument("--response", choices=("present", "absent", "timeout"))
    parser.add_argument("--response-ms", type=float, help="Timestamp della risposta sul clock del CSV")
    parser.add_argument("--kind", choices=("demo", "experiment"), default="demo")
    parser.add_argument("--clutter", choices=("low", "high"), default="low")
    parser.add_argument("--participant", help="ID pseudonimo per un singolo trial")
    parser.add_argument("--settings", type=Path, help="JSON con i parametri del pilot")
    parser.add_argument("--output", type=Path, help="File JSON o cartella per metrics.json")
    args = parser.parse_args()
    try:
        source = args.gaze or args.trials
        destination = args.output or Path(__file__).resolve().parents[1] / "outputs" / f"{source.stem}-metrics"
        output = destination if destination.suffix.lower() == ".json" else destination / "metrics.json"
        output = output.resolve()
        if output.exists():
            raise FileExistsError(f"Il file esiste già: {output}. Scegli un altro --output.")
        if not args.annotation.is_dir():
            raise ValueError("--annotation must be a directory of native X-AnyLabeling JSON files")
        catalog = json.loads(args.scene_config.read_text(encoding="utf-8-sig"))["scenes"]
        settings = dict(eye=0, velocity_deg_s=20, minimum_ms=100, max_gap_ms=50, margin_px=0,
                        min_depth_alpha=0.5, depth_rel_tolerance=0.03,
                        min_valid_fraction=0.70, bootstrap_reps=2000, seed=42)
        if args.settings:
            overrides = json.loads(args.settings.read_text(encoding="utf-8-sig"))
            if unknown := set(overrides).difference(settings):
                raise ValueError(f"Impostazioni sconosciute: {', '.join(sorted(unknown))}")
            settings.update(overrides)
        if (settings["eye"] not in (0, 1)
                or not all(math.isfinite(settings[key]) and settings[key] > 0
                           for key in ("velocity_deg_s", "minimum_ms", "max_gap_ms", "depth_rel_tolerance"))
                or not math.isfinite(settings["margin_px"]) or settings["margin_px"] < 0
                or not 0 < settings["min_depth_alpha"] <= 1 or not 0 <= settings["min_valid_fraction"] <= 1
                or type(settings["bootstrap_reps"]) is not int or settings["bootstrap_reps"] < 1
                or type(settings["seed"]) is not int):
            raise ValueError("Invalid gaze or projection settings")
        metrics, traces, scenes, ids = [], {}, {}, set()
        active_scene = None
        trial_rows = [direct_trial(args, catalog)] if args.gaze else load_trials(args.trials)
        for trial in trial_rows:
            trial_id = trial["trial_id"]
            if trial_id in ids:
                raise ValueError(f"trial_id duplicato: {trial_id}")
            ids.add(trial_id)
            path = (args.gaze if args.gaze else args.trials.parent / trial["trace"]).resolve()
            if path not in traces:
                traces[path] = load_trace(path, settings["eye"])
            if args.gaze:
                times = traces[path][0]
                if not times:
                    raise ValueError(f"Nessun campione per l'occhio {settings['eye']} nel file {path.name}")
                if trial["start_ms"] is None:
                    trial["start_ms"] = times[0]
                if trial["end_ms"] is None:
                    trial["end_ms"] = times[-1]
            try:
                scene_id = trial["scene"]
                if scene_id not in scenes:
                    scenes[scene_id] = ImageAOI(catalog[scene_id], args.scene_config.parent,
                                                args.annotation, settings)
                scene = scenes[scene_id]
                if active_scene is not None and scene is not active_scene:
                    active_scene.release_geometry()
                active_scene = scene
                result = analyze_trial(trial, scene, *traces[path], settings)
            except (TypeError, ValueError, KeyError) as error:
                raise ValueError(f"Trial {trial_id}: {error}") from error
            layout, _, scene_condition = scene_id.rpartition("_")
            result.update(
                layout=trial.get("layout") or (layout if scene_condition.lower() in ("tp", "ta") else scene_id),
                condition="TP" if trial["target_present"] else "TA",
                mode=trial.get("mode") or trial["kind"],
                pose=trial.get("pose") or None,
            )
            metrics.append({field: result[field] for field in TRIAL_FIELDS + ATTENTION_FIELDS})
        if not metrics:
            raise ValueError("Il file deve contenere almeno un trial")
        report = {"trials": metrics}
        serialized = json.dumps(report, indent=2, allow_nan=False)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as file:
            file.write(serialized + "\n")
        print(f"Risultati in {output}")
    except (OSError, ValueError, TypeError, KeyError, csv.Error, ImportError, RuntimeError) as error:
        parser.exit(2, f"Errore: {error}\n")


if __name__ == "__main__":
    main()
