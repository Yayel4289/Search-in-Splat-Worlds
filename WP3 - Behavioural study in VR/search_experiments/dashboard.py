"""Minimal operator dashboard for randomized EyeNavGS search trials."""
import argparse
import csv
import json
import os
import re
import secrets
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from tkinter import simpledialog, ttk

HERE = Path(__file__).resolve().parent
WP3 = HERE.parent
WORKSPACE = WP3.parents[2]
POSITIONS = WP3 / "initial_positions"
DEFAULT_SCENE_CONFIG = HERE / "v2-scenes.json"
SCENES = (("layoutA", "TP"), ("layoutA", "TA"), ("layoutB", "TP"), ("layoutB", "TA"))
TARGETS = {"layoutA": "keyboard", "layoutB": "mouse"}
POSES = range(1, 6)
RESPONSES = {"Found": "present", "Not found": "absent"}
sys.path.insert(0, str(WP3))
from replay.replay_trial import export_replay
from metrics.reports import ATTENTION_FIELDS, TRIAL_FIELDS
from metrics.sampled_gaze import sampled_metrics
from metrics.target_volume import estimate_attention


def randomized_plan(scenes=SCENES):
    entries = [(l, c, p) for l, c in scenes for p in POSES]
    back_facing = {("layoutA", "TP", 2), ("layoutA", "TA", 2),
                   ("layoutB", "TP", 3), ("layoutB", "TA", 4)}
    rng = secrets.SystemRandom()

    def build(order, remaining):
        if not remaining:
            return order
        candidates = list(remaining)
        rng.shuffle(candidates)
        for entry in candidates:
            if order and (entry[:2] == order[-1][:2] or entry[2] == order[-1][2]
                          or (entry in back_facing and order[-1] in back_facing)):
                continue
            if len(order) >= 2 and entry[0] == order[-1][0] == order[-2][0]:
                continue
            result = build(order + [entry], [item for item in remaining if item != entry])
            if result is not None:
                return result
        return None

    result = build([], entries)
    if result is None:
        raise ValueError("No experiment order satisfies the scene spacing constraints.")
    return result


def build_plan(mode, *, confirm_b_ta=False):
    entries = ([(l, c, p) for l, c in SCENES for p in POSES]
               if mode == "test" else randomized_plan())
    return [dict(id=f"trial-{i:03d}", layout=l, condition=c, pose=p, status="pending",
                 target=TARGETS[l], diagnostic=(l, c) == ("layoutB", "TA") and not confirm_b_ta, mode=mode)
            for i, (l, c, p) in enumerate(entries, 1)]


def viewer_path(workspace):
    return workspace / "WP3/EyeNavGS_Software/install/bin/SIBR_gaussianViewer_app.exe"


def model_path(workspace, layout, condition):
    return workspace / "WP1/outputs/3DGS outputs/v2" / layout / condition


def pose_path(layout, condition, pose):
    return POSITIONS / "poses" / layout / condition / f"{layout}-{condition}-{pose:02d}.json"


def missing_trial_inputs(workspace, scenes, poses=POSES):
    paths = []
    for layout, condition in scenes:
        paths.append(model_path(workspace, layout, condition) / "point_cloud/iteration_30000/point_cloud.ply")
        paths.extend(pose_path(layout, condition, pose) for pose in poses)
    return [path for path in paths if not path.is_file()]


def trace_times(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        times = [float(r["elapsed_ms"]) for r in csv.DictReader(file) if r["ViewIndex"] == "0"]
    if len(times) < 2 or times[-1] <= times[0]:
        raise ValueError(f"{path.name} has no usable recording interval.")
    return times[0], times[-1]


def trial_output_dir(session, trial, kind):
    # Older manifests store exports in session-level folders.
    return session / trial.get("run_directory", kind)


def trial_with_operator_note(trial, output):
    note = output.with_name(output.name.removesuffix("_metrics.json") + "_operator_note.json")
    if note.is_file():
        reported_object = json.loads(note.read_text(encoding="utf-8-sig")).get("reported_object")
        if reported_object:
            return dict(trial, reported_object=reported_object)
    return trial


def write_trial_metrics(output, report):
    export = {field: report[field] for field in TRIAL_FIELDS}
    export["attention"] = {field: report["attention"][field] for field in ATTENTION_FIELDS}
    output.write_text(json.dumps(export, indent=2) + "\n", encoding="utf-8")


def run_metrics(trial, session, args):
    if trial.get("diagnostic"):
        raise ValueError("Layout B TA is diagnostic until mouse absence is confirmed.")
    if not trial.get("response"):
        raise ValueError("Select Found or Not found before exporting metrics.")
    scene_key = f"{trial['layout']}_{trial['condition'].lower()}"
    trace = session / trial["trace"]
    start, end = trace_times(trace)
    output = trial_output_dir(session, trial, "metrics") / f"{trial['id']}_metrics.json"
    output.parent.mkdir(exist_ok=True)
    trial = trial_with_operator_note(trial, output)
    target = trial.get("target", "keyboard" if trial["layout"] == "layoutA" else None)
    if trial["response"] == "wrong_object" or (trial.get("reported_object") and trial["reported_object"] != target):
        return write_behavioral_metrics(trial, trace, start, end, output,
                                        "Reported object does not match the trial target")
    if target is None:
        return write_behavioral_metrics(trial, trace, start, end, output, "The original run did not record a target")
    if trial["condition"] == "TA":
        return write_behavioral_metrics(trial, trace, start, end, output, "Target absent by design")
    if not args.scene_config.is_file() or not args.annotations.is_dir():
        return write_behavioral_metrics(trial, trace, start, end, output,
                                        "Local scene catalog or annotations unavailable")
    catalog = json.loads(args.scene_config.read_text(encoding="utf-8-sig"))["scenes"]
    entry = catalog.get(scene_key)
    if not entry:
        return write_behavioral_metrics(trial, trace, start, end, output, "No annotation set for this scene")
    labels = set()
    for path in (args.annotations / entry.get("annotation_subdir", "")).glob("*.json"):
        annotation = json.loads(path.read_text(encoding="utf-8-sig"))
        labels.update(shape["label"] for shape in annotation.get("shapes", []))
    if trial["condition"] == "TP" and target not in labels:
        found = ", ".join(sorted(labels)) or "none"
        return write_behavioral_metrics(trial, trace, start, end, output,
                                        f"{target} AOI missing; available labels: {found}")
    root = args.workspace
    if args.scene_config != DEFAULT_SCENE_CONFIG:
        root = Path(os.path.expandvars(entry.get("data_root", ".")))
        if not root.is_absolute():
            root = args.scene_config.parent / root
    expected = Path(trial["model"]) / "point_cloud/iteration_30000/point_cloud.ply"
    if (root / entry["model"]).resolve() != expected.resolve():
        return write_behavioral_metrics(trial, trace, start, end, output,
                                        f"Metrics config does not match the recorded checkpoint for {scene_key}")
    spawn = trial.get("spawn", {})
    report = write_behavioral_metrics(trial, trace, start, end, output, "Target volume not yet estimated")
    try:
        attention = estimate_attention(
            trace, target, spawn.get("target_estimate_scene_xyz"), float(spawn["viewer_args"][10]),
            root / entry["cameras"], args.annotations / entry.get("annotation_subdir", ""),
            entry["render_camera_map"], report["rt_ms"],
        )
        report.update(attention=attention, aoi_status=attention["status"],
                      aoi_reason=None if attention["status"] == "estimated" else attention["status"])
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        report["aoi_reason"] = str(error)
    write_trial_metrics(output, report)
    if not args.metrics_python:
        return report
    aoi_output = output.with_name(f"{trial['id']}_aoi.json")
    command = [args.metrics_python, str(WP3 / "metrics/analyze_search.py"),
               "--scene-config", str(args.scene_config), "--annotation", str(args.annotations),
               "--scene", scene_key, "--target", target, "--gaze", str(trace),
               "--layout", trial["layout"], "--pose", str(trial["pose"]),
               "--kind", "experiment", "--participant", trial.get("participant", session.name.rsplit("_", 3)[0]),
               "--start-ms", str(start), "--end-ms", str(end), "--response", trial["response"]]
    if trial["condition"] == "TA":
        command.append("--target-absent")
    if trial["response"] != "timeout":
        command += ["--response-ms", str(end)]
    log_path = output.with_suffix(".log")
    try:
        with tempfile.TemporaryDirectory(dir=output.parent) as temp:
            pending = Path(temp) / "aoi.json"
            with log_path.open("w") as log:
                subprocess.run(command + ["--output", str(pending)], cwd=WP3.parents[1],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            pending.replace(aoi_output)
    except (OSError, subprocess.SubprocessError):
        report["surface_aoi"] = {"status": "unavailable", "log": log_path.name}
    else:
        report["surface_aoi"] = {"status": "exported", "report": aoi_output.name}
    write_trial_metrics(output, report)
    return report


def score_trial(trial, target, duration):
    present, response = trial["condition"] == "TP", trial.get("response")
    outcomes = {(True, "present"): "hit", (True, "absent"): "miss",
                (False, "present"): "false_alarm", (False, "absent"): "correct_rejection"}
    outcome = outcomes.get((present, response), response)
    reported = trial.get("reported_object")
    mismatch = bool(reported and reported != target)
    return dict(outcome=outcome,
                response_consistency="object_mismatch" if mismatch else "no_conflicting_object_report",
                include_in_target_success_analysis=not mismatch and target is not None,
                rt_ms=duration if not mismatch and outcome in {"hit", "correct_rejection"} else None)


def write_behavioral_metrics(trial, trace, start, end, output, reason):
    with trace.open(newline="", encoding="utf-8-sig") as file:
        rows = [r for r in csv.DictReader(file) if r["ViewIndex"] == "0"]
    valid = sum(r.get("GazeValid", "").strip().lower() in {"1", "true"} for r in rows)
    times = [float(r["elapsed_ms"]) for r in rows]
    intervals = [b - a for a, b in zip(times, times[1:]) if b > a]
    present, response = trial["condition"] == "TP", trial["response"]
    target = trial.get("target", "keyboard" if trial["layout"] == "layoutA" else None)
    reported = trial.get("reported_object")
    score = score_trial(trial, target, end-start)
    center = trial.get("spawn", {}).get("target_estimate_scene_xyz") if present and target else None
    sampled = sampled_metrics(trace, center)
    result = dict(trial_id=trial["id"], layout=trial["layout"], condition=trial["condition"],
                  mode=trial.get("mode", "unspecified"),
                  pose=trial["pose"], target_id=target, reported_object=reported,
                  response=response, start_ms=start, end_ms=end,
                  outcome_basis="operator-recorded participant response",
                  observed_duration_ms=end-start,
                  operator_response_elapsed_ms=end-start if response in {"present", "absent", "wrong_object"} else None,
                  left_eye_samples=len(rows), left_eye_valid_gaze_samples=valid,
                  left_eye_valid_gaze_fraction=valid / len(rows) if rows else None,
                  median_left_eye_interval_ms=statistics.median(intervals) if intervals else None,
                  max_left_eye_interval_ms=max(intervals, default=None),
                  left_eye_intervals_over_50_ms=sum(dt > 50 for dt in intervals),
                  sampled_gaze=sampled,
                  target_center_proxy_note="Angular proximity to an estimated model point, not verified gaze on the object"
                  if center is not None else None,
                  attention=dict(status="unavailable", ttff_ms=None, scanning_ms=None,
                                 dwell_ms=None, fixations_before_target=None, verification_ms=None),
                  aoi_status="unavailable", aoi_reason=reason, **score)
    write_trial_metrics(output, result)
    return result


def export_session_performance(session, plan):
    scored = {"hit", "miss", "false_alarm", "correct_rejection"}
    counts = dict.fromkeys(("hit", "miss", "false_alarm", "correct_rejection", "timeout"), 0)
    correct_rt = []
    included, excluded = [], 0
    for trial in plan:
        reports = []
        for attempt in [*trial.get("history", []), trial]:
            if attempt.get("status") != "saved":
                continue
            run = attempt.get("run_id", attempt["id"])
            path = trial_output_dir(session, attempt, "metrics") / f"{run}_metrics.json"
            if path.is_file():
                report = json.loads(path.read_text(encoding="utf-8-sig"))
                if "outcome" not in report:
                    trial_data = trial_with_operator_note(attempt, path)
                    start, end = trial_data.get("start_ms"), trial_data.get("end_ms")
                    if (start is None or end is None) and trial_data.get("trace"):
                        start, end = trace_times(session / trial_data["trace"])
                    duration = float(end) - float(start) if start is not None and end is not None else None
                    report = score_trial(trial_data, report.get("target_id"), duration)
                reports.append((run, report))
        eligible = next(((run, report) for run, report in reports
                         if report.get("include_in_target_success_analysis") is True
                         and report.get("outcome") in counts), None)
        if eligible is None:
            excluded += bool(reports)
            continue
        run, report = eligible
        included.append(run)
        counts[report["outcome"]] += 1
        if report["outcome"] in {"hit", "correct_rejection"} and report.get("rt_ms") is not None:
            correct_rt.append(report["rt_ms"])
    denominator = sum(counts[label] for label in scored)
    correct = counts["hit"] + counts["correct_rejection"]
    result = dict(mode=plan[0].get("mode", "unspecified") if plan else "unspecified",
                  outcome_counts=counts, scored_responses=denominator,
                  accuracy=correct / denominator if denominator else None,
                  accuracy_including_timeouts=correct / (denominator + counts["timeout"])
                  if denominator + counts["timeout"] else None,
                  correct_rt_ms=dict(n=len(correct_rt), mean=statistics.mean(correct_rt) if correct_rt else None,
                                     median=statistics.median(correct_rt) if correct_rt else None),
                  included_attempts=included, trial_entries_excluded=excluded,
                  retry_policy="first eligible exported attempt per assigned trial")
    (session / "performance_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


class Dashboard:
    def __init__(self, window, args):
        self.window, self.args = window, args
        self.session = HERE / "outputs" / f"{args.participant}_{datetime.now():%Y%m%d_%H%M%S}_{secrets.token_hex(2)}"
        self.session.mkdir(parents=True)
        self.plan = build_plan(args.mode, confirm_b_ta=args.confirm_b_ta)
        self.index, self.process, self.pending = -1, None, None
        self.relaunch_index = None
        self.browsing_archive = False
        self.live_session = None
        self.focus_lost_at = None
        self.state, self.job = "idle", None
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.save()
        self.build_ui()
        window.protocol("WM_DELETE_WINDOW", self.close)
        self.refresh()
        window.after(100, self.poll)

    def build_ui(self):
        window = self.window
        window.title("Search experiments")
        window.geometry("1030x800")
        window.minsize(910, 670)
        window.configure(background="#0c1220")
        window.columnconfigure(0, weight=1)
        style = ttk.Style(window)
        style.theme_use("clam")
        surface, text, muted, line = "#171f30", "#f0f4fc", "#a9b5cb", "#394960"
        style.configure(".", font=("Segoe UI", 10), background="#0c1220", foreground=text)
        style.configure("Card.TFrame", background=surface)
        style.configure("Card.TLabel", background=surface, foreground=text)
        style.configure("Muted.Card.TLabel", foreground=muted)
        style.configure("Title.TLabel", font=("Segoe UI", 26, "bold"))
        style.configure("Section.Card.TLabel", font=("Segoe UI", 14, "bold"))
        style.configure("Trial.Card.TLabel", font=("Segoe UI", 23, "bold"))
        style.configure("State.Card.TLabel", font=("Segoe UI", 11, "bold"), foreground="#8be2d0")
        style.configure("Recording.Card.TLabel", font=("Segoe UI", 11, "bold"), foreground="#ff9d9a")
        for name, normal, hover, foreground in (
            ("TButton", "#26354e", "#344969", text),
            ("Primary.TButton", "#91baff", "#b2ceff", "#0c1930"),
            ("Stop.TButton", "#ff9d9a", "#ffbcb9", "#30151c"),
        ):
            style.configure(name, background=normal, foreground=foreground,
                            bordercolor=normal, lightcolor=normal, darkcolor=normal,
                            padding=(14, 9), relief="flat")
            style.map(name, background=[("disabled", "#222c40"), ("active", hover)],
                      foreground=[("disabled", "#8290aa")], bordercolor=[("focus", "#b2ceff")])
        style.configure("TCombobox", fieldbackground="#222f46", background="#26354e",
                        foreground=text, arrowcolor=text, bordercolor=line, padding=6)
        style.map("TCombobox", fieldbackground=[("readonly", "#222f46")],
                  foreground=[("readonly", text)], selectbackground=[("readonly", "#222f46")],
                  selectforeground=[("readonly", text)])
        window.option_add("*TCombobox*Listbox.background", "#222f46")
        window.option_add("*TCombobox*Listbox.foreground", text)
        style.configure("Card.TCheckbutton", background=surface, foreground=text, indicatorcolor="#324565")
        style.map("Card.TCheckbutton", background=[("active", surface)],
                  indicatorcolor=[("selected", "#91baff")])
        style.configure("Horizontal.TProgressbar", troughcolor="#27364d", background="#83d8c6",
                        bordercolor="#27364d", lightcolor="#83d8c6", darkcolor="#83d8c6", thickness=7)

        panel = ttk.Frame(window, padding=(28, 22))
        panel.grid(sticky="ew")
        panel.columnconfigure(0, weight=3, uniform="cards")
        panel.columnconfigure(1, weight=2, uniform="cards")
        ttk.Label(panel, text="Search experiments", style="Title.TLabel").grid(row=0, column=0, sticky="w")
        header = ttk.Frame(panel)
        header.grid(row=0, column=1, sticky="e")
        ttk.Label(header, text=f"{self.args.participant}  /  Gaze {self.args.eye_tracking.upper()}",
                  foreground=muted).grid(row=0, column=0, padx=(0, 10))
        ttk.Label(header, text="Mode").grid(row=0, column=1, padx=(0, 5))
        self.mode = tk.StringVar(value=self.args.mode.title())
        self.mode_picker = ttk.Combobox(header, textvariable=self.mode, values=("Test", "Experiment"),
                                       width=12, state="readonly")
        self.mode_picker.grid(row=0, column=2)
        self.mode_picker.bind("<<ComboboxSelected>>", lambda _: self.change_mode())
        archive_bar = ttk.Frame(panel, style="Card.TFrame", padding=(12, 8))
        archive_bar.grid(row=1, columnspan=2, sticky="ew", pady=(12, 0))
        archive_bar.columnconfigure(1, weight=1)
        ttk.Label(archive_bar, text="Saved sessions", style="Card.TLabel").grid(row=0, column=0, sticky="w")
        self.archive_selection = tk.StringVar()
        self.archive_picker = ttk.Combobox(archive_bar, textvariable=self.archive_selection, state="readonly")
        self.archive_picker.grid(row=0, column=1, sticky="ew", padx=(12, 8))
        self.archive_picker.bind("<<ComboboxSelected>>", lambda _: self.refresh())
        self.button_archive = ttk.Button(archive_bar, text="Open saved session", command=self.open_session)
        self.button_archive.grid(row=0, column=2, padx=(0, 6))
        self.button_live = ttk.Button(archive_bar, text="Return to active session", command=self.switch_session)
        self.button_live.grid(row=0, column=3)
        self.session_label = ttk.Label(archive_bar, style="Muted.Card.TLabel")
        self.session_label.grid(row=1, column=0, columnspan=4, sticky="w", pady=(5, 0))
        self.refresh_archives()

        self.test_panel = ttk.Frame(panel, style="Card.TFrame", padding=(12, 8))
        self.test_panel.grid(row=2, columnspan=2, sticky="ew", pady=(8, 0))
        self.test_layout = tk.StringVar(value="layoutA")
        self.test_condition = tk.StringVar(value="Target present")
        ttk.Label(self.test_panel, text="Layout", style="Card.TLabel").grid(row=0, column=0, sticky="w")
        self.test_layout_picker = ttk.Combobox(self.test_panel, textvariable=self.test_layout,
                                              values=("layoutA", "layoutB"), width=12, state="readonly")
        self.test_layout_picker.grid(row=0, column=1, padx=(8, 16))
        self.test_condition_picker = ttk.Combobox(self.test_panel, textvariable=self.test_condition,
                                                 values=("Target present", "Target absent"),
                                                 width=16, state="readonly")
        self.test_condition_picker.grid(row=0, column=2)
        for picker in (self.test_layout_picker, self.test_condition_picker):
            picker.bind("<<ComboboxSelected>>", lambda _: self.refresh())
        self.test_target_label = ttk.Label(self.test_panel, style="Muted.Card.TLabel")
        self.test_target_label.grid(row=0, column=3, sticky="w", padx=12)
        ttk.Label(self.test_panel, text="Pose", style="Card.TLabel").grid(row=0, column=4, padx=(8, 5))
        self.test_pose = tk.StringVar(value="01")
        self.test_pose_picker = ttk.Combobox(self.test_panel, textvariable=self.test_pose,
                                             values=("01", "02", "03", "04", "05"), width=4, state="readonly")
        self.test_pose_picker.grid(row=0, column=5)
        self.test_pose_button = ttk.Button(self.test_panel, text="Launch selected pose", command=self.launch_test_pose)
        self.test_pose_button.grid(row=0, column=6, padx=(8, 0))

        trial_panel = ttk.Frame(panel, style="Card.TFrame", padding=20)
        trial_panel.grid(row=3, column=0, sticky="nsew", padx=(0, 8), pady=(12, 12))
        trial_panel.columnconfigure(0, weight=1)
        self.trial_title = ttk.Label(trial_panel, style="Trial.Card.TLabel")
        self.trial_title.grid(row=0, column=0, sticky="w")
        self.state_label = ttk.Label(trial_panel, style="State.Card.TLabel")
        self.state_label.grid(row=1, column=0, sticky="w", pady=(1, 8))
        self.status = tk.StringVar(value="Start SteamVR and put on the headset.")
        ttk.Label(trial_panel, textvariable=self.status, wraplength=455, style="Muted.Card.TLabel",
                  justify="left").grid(row=2, column=0, sticky="ew")
        self.progress = ttk.Progressbar(trial_panel, maximum=len(self.plan))
        self.progress.grid(row=3, column=0, sticky="ew", pady=(13, 3))
        self.progress_label = ttk.Label(trial_panel, style="Muted.Card.TLabel")
        self.progress_label.grid(row=4, column=0, sticky="w")

        controls = ttk.Frame(trial_panel, style="Card.TFrame")
        controls.grid(row=5, column=0, sticky="ew", pady=(12, 0))
        controls.columnconfigure((0, 1), weight=1, uniform="controls")
        self.buttons = {}
        self.button(controls, "next", "Launch next scene", self.launch, 0, 0, "Primary.TButton")
        self.button(controls, "skip", "Skip trial", self.skip, 0, 1)
        self.button(controls, "start", "Start recording", lambda: self.send("start"), 1, 0, "Primary.TButton")
        self.button(controls, "stop", "Stop recording", self.stop, 1, 1, "Stop.TButton")
        self.response = tk.StringVar()
        ttk.Label(controls, text="Participant response", style="Muted.Card.TLabel").grid(row=2, column=0,
                                                                                         sticky="w", pady=6)
        self.response_picker = ttk.Combobox(controls, textvariable=self.response, state="readonly",
                                            values=tuple(RESPONSES))
        self.response_picker.grid(row=2, column=1, sticky="ew", padx=3)
        self.response_picker.bind("<<ComboboxSelected>>", lambda _: self.save_late_response())

        self.button(controls, "previous", "Previous trial", self.previous_trial, 3, 0)
        self.button(controls, "retry", "Retry scene", lambda: self.relaunch(self.index), 3, 1)

        exports = ttk.Frame(panel, style="Card.TFrame", padding=20)
        exports.grid(row=3, column=1, sticky="nsew", padx=(8, 0), pady=(12, 12))
        exports.columnconfigure((0, 1), weight=1, uniform="exports")
        ttk.Label(exports, text="Exports", style="Section.Card.TLabel").grid(row=0, columnspan=2, sticky="w")
        self.saved_count = ttk.Label(exports, style="Muted.Card.TLabel")
        self.saved_count.grid(row=1, columnspan=2, sticky="w", pady=(4, 12))
        self.selection = tk.StringVar()
        self.saved = ttk.Combobox(exports, textvariable=self.selection, state="readonly")
        self.saved.grid(row=2, columnspan=2, sticky="ew", pady=(0, 5))
        self.saved.bind("<<ComboboxSelected>>", lambda _: self.describe_run())
        for slot, (name, label, kinds) in enumerate([
            ("replay", "Replay selected", ["replay"]), ("metrics", "Metrics selected", ["metrics"]),
            ("all_replay", "Replay all", ["replay"]), ("all_metrics", "Metrics all", ["metrics"]),
        ]):
            self.button(exports, name, label,
                        lambda k=kinds, bulk=name.startswith("all"): self.export(k, bulk), 3 + slot // 2, slot % 2)
        self.button(exports, "all", "Export all", lambda: self.export(["replay", "metrics"], True), 5, 0)
        self.buttons["all"].grid_configure(columnspan=2)
        self.button(exports, "play_gaze", "Play gaze replay", self.open_video, 6, 0)
        self.buttons["play_gaze"].grid_configure(columnspan=2)
        self.button(exports, "view_metrics", "View metrics", self.view_metrics, 7, 0)
        self.button(exports, "rename", "Rename run", self.rename_run, 7, 1)
        self.button(exports, "folder", "Open run folder", self.open_run_folder, 8, 0)
        self.buttons["folder"].grid_configure(columnspan=2)

        operator = ttk.Frame(panel, style="Card.TFrame", padding=(20, 12))
        operator.grid(row=4, columnspan=2, sticky="ew")
        operator.columnconfigure(0, weight=1)
        self.show_details = tk.BooleanVar(value=True)
        ttk.Checkbutton(operator, text="Show operator-only scene and pose details", style="Card.TCheckbutton",
                        variable=self.show_details, command=self.refresh).grid(row=0, sticky="w")
        self.details = ttk.Label(operator, wraplength=820, justify="left", style="Muted.Card.TLabel")
        self.details.grid(row=1, sticky="ew", pady=(8, 0))
        self.details.grid_remove()

    def button(self, panel, name, text, action, row, column, style="TButton"):
        self.buttons[name] = ttk.Button(panel, text=text, command=action, style=style)
        self.buttons[name].grid(row=row, column=column, padx=3, pady=4, sticky="ew")

    def change_mode(self):
        if self.index >= 0 or self.browsing_archive or self.state != "idle":
            return
        mode = self.mode.get().lower()
        if mode == "experiment":
            missing = missing_trial_inputs(self.args.workspace, SCENES)
            if missing:
                self.mode.set(self.plan[0]["mode"].title())
                self.status.set(f"Cannot start the full experiment. Missing: {missing[0]}")
                return
        self.plan = build_plan(mode, confirm_b_ta=self.args.confirm_b_ta)
        self.progress.configure(maximum=len(self.plan))
        self.save()
        self.status.set("Ordered scene check." if mode == "test" else "Randomized experiment.")
        self.refresh()

    def test_indices(self):
        layout = self.test_layout.get()
        condition = "TP" if self.test_condition.get() == "Target present" else "TA"
        return [i for i, t in enumerate(self.plan) if (t["layout"], t["condition"]) == (layout, condition)]

    def launch_test_pose(self):
        if self.browsing_archive or self.state != "idle" or self.job or not self.plan:
            return
        if self.plan[0].get("mode") != "test":
            return
        pose = int(self.test_pose.get())
        index = next((i for i in self.test_indices() if self.plan[i]["pose"] == pose), None)
        if index is not None:
            self.launch(index)

    def navigation(self):
        if self.browsing_archive:
            return None, None, False
        if not self.plan or self.plan[0].get("mode") != "test":
            return (self.index + 1 if self.index + 1 < len(self.plan) else None,
                    self.index - 1 if self.index > 0 else None, self.index >= 0)
        indices = self.test_indices()
        if self.index not in indices:
            pending = next((i for i in indices if self.plan[i]["status"] == "pending"), None)
            return pending if pending is not None else (indices[0] if indices else None), None, False
        position = indices.index(self.index)
        return (indices[position + 1] if position + 1 < len(indices) else None,
                indices[position - 1] if position > 0 else None, True)

    def previous_trial(self):
        _, previous, _ = self.navigation()
        if previous is not None:
            self.relaunch(previous)

    @property
    def trial(self):
        return self.plan[self.index]

    def save(self):
        manifest = self.session / "operator_manifest.json"
        temporary = manifest.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.plan, indent=2) + "\n", encoding="utf-8")
        temporary.replace(manifest)

    @staticmethod
    def attempted_runs(plan):
        return [attempt for trial in plan for attempt in [*trial.get("history", []), trial]
                if attempt["status"] != "pending" or attempt.get("run_id")]

    def saved_attempts(self):
        return [attempt for attempt in self.attempted_runs(self.plan)
                if attempt["status"] in {"saved", "partial"} and "trace" in attempt
                and (self.session / attempt["trace"]).is_file()]

    def listed_attempts(self):
        return self.attempted_runs(self.plan) if self.browsing_archive else self.saved_attempts()

    @staticmethod
    def attempt_id(attempt):
        return attempt.get("run_id", attempt["id"])

    def attempt_label(self, attempt):
        run_id = self.attempt_id(attempt)
        parts = [run_id]
        if attempt.get("name"):
            parts.append(attempt["name"])
        if self.browsing_archive:
            parts.append("no recording" if "trace" not in attempt else attempt["status"])
        return "  |  ".join(parts)

    def selected_attempt(self):
        return next((t for t in self.listed_attempts() if self.selection.get() == self.attempt_label(t)), None)

    def run_folder(self, attempt):
        path = attempt.get("run_directory") or f"runs/{self.attempt_id(attempt)}"
        return self.session / path

    def open_run_folder(self):
        attempt = self.selected_attempt()
        if attempt:
            try:
                os.startfile(str(self.run_folder(attempt)))
            except OSError as error:
                self.status.set(str(error))

    def describe_run(self):
        attempt = self.selected_attempt()
        if self.browsing_archive and attempt:
            run = self.attempt_id(attempt)
            if not attempt.get("trace") or not (self.session / attempt["trace"]).is_file():
                self.status.set(f"{run}: no recording. Open the run folder to inspect the logs.")
            elif self.output_path(attempt, "replay", "gaze_merged.mp4").is_file():
                self.status.set(f"{run}: gaze video available.")
            else:
                self.status.set(f"{run}: recording available. Use Replay selected to generate the video.")
        self.refresh()

    def rename_run(self):
        attempt = self.selected_attempt()
        if attempt:
            name = simpledialog.askstring("Rename run", "Run name", initialvalue=attempt.get("name", ""),
                                          parent=self.window)
            if name is not None:
                attempt["name"] = " ".join(name.split())[:75]
                self.save()
                self.selection.set(self.attempt_label(attempt))
                self.refresh()

    def refresh_archives(self):
        self.archive_manifests = {}
        active = self.live_session[0] if self.browsing_archive else self.session
        manifests = sorted((HERE / "outputs").glob("*/operator_manifest.json"),
                           key=lambda path: path.parent.name, reverse=True)
        for manifest in manifests:
            if manifest.parent == active:
                continue
            try:
                plan = json.loads(manifest.read_text(encoding="utf-8-sig"))
                attempted = self.attempted_runs(plan)
                count = sum(a["status"] in {"saved", "partial"} and bool(a.get("trace"))
                            and (manifest.parent / a["trace"]).is_file() for a in attempted)
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                continue
            self.archive_manifests[f"{manifest.parent.name}  |  {len(attempted)} runs, {count} recordings"] = manifest
        self.archive_picker["values"] = list(self.archive_manifests)
        if self.archive_selection.get() not in self.archive_manifests:
            self.archive_selection.set("Select a saved session")

    def open_session(self):
        manifest = self.archive_manifests.get(self.archive_selection.get())
        if manifest:
            self.load_session(manifest)

    def load_session(self, manifest):
        manifest = Path(manifest).resolve()
        if manifest.name != "operator_manifest.json" or (HERE / "outputs").resolve() not in manifest.parents:
            self.status.set("Choose an operator_manifest.json inside the outputs directory.")
            return
        try:
            plan = json.loads(manifest.read_text(encoding="utf-8-sig"))
            if not isinstance(plan, list) or not all(isinstance(t, dict) and {"id", "status"} <= t.keys() for t in plan):
                raise ValueError("Invalid operator manifest.")
        except (OSError, ValueError) as error:
            self.status.set(str(error))
            return
        if not self.browsing_archive:
            self.live_session = self.session, self.plan, self.index, self.selection.get()
        self.session, self.plan = manifest.parent, plan
        self.index = -1
        self.browsing_archive = True
        attempts = self.saved_attempts() or self.listed_attempts()
        self.selection.set(self.attempt_label(attempts[0]) if attempts else "")
        self.status.set(f"Saved session: {self.session.name}. No trials were launched." if not attempts
                        else f"Saved session: {self.session.name}")
        self.describe_run()

    def switch_session(self):
        if self.browsing_archive:
            self.session, self.plan, self.index, selection = self.live_session
            self.selection.set(selection)
            self.browsing_archive = False
            self.archive_selection.set("Select a saved session")
            self.status.set("Returned to the active session.")
            self.refresh_archives()
            self.refresh()
        else:
            self.open_session()

    def output_path(self, attempt, kind, suffix):
        return trial_output_dir(self.session, attempt, kind) / f"{self.attempt_id(attempt)}_{suffix}"

    def open_video(self):
        attempt = self.selected_attempt()
        if attempt:
            try:
                os.startfile(str(self.output_path(attempt, "replay", "gaze_merged.mp4")))
            except OSError as error:
                self.status.set(str(error))

    def view_metrics(self):
        attempt = self.selected_attempt()
        if not attempt:
            return
        try:
            contents = self.output_path(attempt, "metrics", "metrics.json").read_text(encoding="utf-8-sig")
        except OSError as error:
            self.status.set(str(error))
            return
        window = tk.Toplevel(self.window)
        window.title(f"Metrics | {self.attempt_label(attempt)}")
        text = tk.Text(window, wrap="word", width=98, height=28, background="#171f30",
                       foreground="#f0f4fc", padx=16, pady=12)
        scrollbar = ttk.Scrollbar(window, command=text.yview)
        text.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        text.pack(side="left", fill="both", expand=True)
        text.insert("1.0", contents)
        text.configure(state="disabled")

    def refresh(self):
        saved = self.saved_attempts()
        available = [self.attempt_label(t) for t in self.listed_attempts()]
        selected = self.selected_attempt()
        has_trace = bool(selected and selected.get("trace") and (self.session / selected["trace"]).is_file())
        response_enabled = not self.browsing_archive and self.index >= 0 and (
            self.state in {"ready", "recording"} or
            (self.trial["status"] == "saved" and not self.trial.get("response")))
        self.response_picker.configure(state="readonly" if response_enabled else "disabled")
        self.saved["values"] = available
        processed = sum(t["status"] in {"saved", "partial", "skipped", "interrupted"} for t in self.plan)
        self.progress.configure(value=processed)
        self.progress_label.configure(text=f"{processed} of {len(self.plan)} trials processed")
        self.saved_count.configure(text=f"{len(available)} listed  |  {len(saved)} recordings")
        self.trial_title.configure(text=self.trial["id"].upper() if self.index >= 0 else "Start a trial")
        phase = {"idle": "READY", "ready": "WAITING FOR PARTICIPANT", "recording": "●  RECORDING",
                 "waiting": "VIEWER COMMAND PENDING", "closing": "CLOSING SCENE"}
        phase["loading"] = "STARTING VIEWER"
        self.state_label.configure(text="EXPORTING" if self.job else phase[self.state],
                                   style="Recording.Card.TLabel" if self.state == "recording" else "State.Card.TLabel")
        idle = self.state == "idle" and not self.job
        active_mode = self.plan[0].get("mode", "unspecified") if self.plan else "unspecified"
        self.mode.set(active_mode.title())
        self.mode_picker.configure(state="readonly" if idle and self.index < 0 and not self.browsing_archive
                                   else "disabled")
        if active_mode == "test" and not self.browsing_archive:
            self.test_panel.grid()
            picker_state = "readonly" if idle else "disabled"
            self.test_layout_picker.configure(state=picker_state)
            self.test_condition_picker.configure(state=picker_state)
            self.test_pose_picker.configure(state=picker_state)
            self.test_pose_button.configure(state="normal" if idle else "disabled")
            layout = self.test_layout.get()
            diagnostic = any(self.plan[i]["diagnostic"] for i in self.test_indices())
            self.test_target_label.configure(
                text=f"Search target: {TARGETS[layout]}" + ("  |  Diagnostic only" if diagnostic else ""))
        else:
            self.test_panel.grid_remove()
        self.progress.configure(maximum=max(1, len(self.plan)))
        next_index, previous_index, retry = self.navigation()
        flags = {"next": idle and next_index is not None, "start": self.state == "ready",
                 "stop": self.state == "recording", "skip": self.state == "ready"}
        flags.update({key: idle and bool(saved) for key in
                      ("replay", "metrics", "all_replay", "all_metrics", "all")})
        can_relaunch = idle or self.state in {"loading", "ready"}
        flags.update(previous=can_relaunch and previous_index is not None, retry=can_relaunch and retry)
        flags.update(
            rename=bool(selected) and not self.job,
            replay=idle and has_trace,
            metrics=idle and has_trace and selected["status"] == "saved"
            and bool(selected.get("response")) and not selected.get("diagnostic"),
            folder=bool(selected) and self.run_folder(selected).is_dir(),
            play_gaze=bool(selected) and self.output_path(selected, "replay", "gaze_merged.mp4").is_file(),
            view_metrics=bool(selected) and self.output_path(selected, "metrics", "metrics.json").is_file(),
        )
        self.archive_picker.configure(state="readonly" if idle else "disabled")
        self.button_archive.configure(state="normal" if idle and self.archive_selection.get() in self.archive_manifests
                                      else "disabled")
        self.button_live.configure(state="normal" if idle and self.browsing_archive else "disabled")
        prefix = "Archived session" if self.browsing_archive else "Active session"
        self.session_label.configure(text=f"{prefix}: {self.session.name}")
        for name, button in self.buttons.items():
            button.configure(state="normal" if flags[name] else "disabled")
        details = ""
        if self.show_details.get() and (self.index >= 0 or selected):
            t = self.trial if self.process else selected or self.trial
            pose = t.get("spawn", {})
            details = (f"{t['id']}  |  {t['layout']} / {t['condition']} / pose {t['pose']:02d}"
                       f"  |  target: {t.get('target', 'not recorded')}"
                       f"  |  iteration 30000  |  gaze: {self.args.eye_tracking}"
                       f"{'  |  diagnostic only' if t.get('diagnostic') else ''}\n"
                       f"Model: {t.get('model', 'not recorded')}\n"
                       f"Eye center: {pose.get('eye_scene_xyz', 'not recorded')}  |  nominal height: "
                       f"{pose.get('reference_eye_height_m', 'unknown')} m\n"
                       f"Table azimuth: {pose.get('table_yaw_from_initial_deg', 'unknown')} degrees"
                       f"  |  tabletop clearance: {pose.get('eye_above_table_m', 'unknown')} m\n"
                       f"{' '.join(pose.get('viewer_args', []))}")
        self.details.configure(text=details)
        if details:
            self.details.grid()
        else:
            self.details.grid_remove()

    def relaunch(self, index):
        if self.process:
            self.relaunch_index = index
            self.send("close")
        else:
            self.launch(index)

    def launch(self, index=None):
        if index is None:
            index, _, _ = self.navigation()
        if index is None:
            return
        if not self.confirm_pending_response():
            return
        t = self.plan[index]
        l, c, p = t["layout"], t["condition"], t["pose"]
        missing = missing_trial_inputs(self.args.workspace, [(l, c)], poses=(p,))
        if missing:
            self.status.set(f"Cannot launch {t['id']}. Missing: {missing[0]}")
            return
        try:
            spawn = json.loads(pose_path(l, c, p).read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as error:
            self.status.set(f"Cannot load the pose for {t['id']}: {error}")
            return
        self.index = index
        if "run_id" in t:
            t.setdefault("history", []).append({key: value for key, value in t.items() if key != "history"})
        for key in ("trace", "response", "reported_object", "start_ms", "end_ms", "stop_reason", "name"):
            t.pop(key, None)
        attempt = len(t.get("history", [])) + 1
        t["run_id"] = t["id"] if attempt == 1 else f"{t['id']}-attempt-{attempt:02d}"
        t["run_directory"] = f"{l}-{c}-pose-{p:02d}/{t['run_id']}"
        self.run_dir = self.session / t["run_directory"] / "raw"
        self.control = self.run_dir / "control"
        self.control.mkdir(parents=True)
        self.response.set("")
        t["model"] = str(model_path(self.args.workspace, l, c))
        t["spawn"] = spawn
        t.update(status="launched", participant=self.args.participant)
        self.focus_lost_at = None
        self.save()
        command = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                   str(POSITIONS / "Launch-Pose.ps1"), "-Layout", l, "-Condition", c, "-Pose", str(p),
                   "-Workspace", str(self.args.workspace),
                   "-TraceDirectory", str(self.run_dir), "-ControlDirectory", str(self.control),
                   "-EyeTracking", self.args.eye_tracking]
        try:
            with (self.run_dir / "launcher.log").open("w") as log:
                self.process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as error:
            t["status"] = "interrupted"
            self.save()
            self.status.set(str(error))
        else:
            self.state = "loading"
            self.status.set(f"Loading {t['run_id']}. Put on the headset and wait for SteamVR.")
        self.refresh()

    def send(self, command):
        temp = self.control / "command.tmp"
        temp.write_text(command + "\n", encoding="ascii")
        temp.replace(self.control / "command.txt")
        self.pending = (command, time.monotonic() + 30)
        self.state = "waiting"
        self.status.set(f"Waiting for viewer: {command}...")
        self.refresh()

    def stop(self):
        response = RESPONSES.get(self.response.get())
        if response:
            self.trial["response"] = response
        self.send("stop")

    def save_late_response(self):
        response = RESPONSES.get(self.response.get())
        if response and not self.browsing_archive and self.index >= 0 and self.trial["status"] == "saved":
            self.trial["response"] = response
            self.save()
            self.refresh()

    def confirm_pending_response(self):
        if self.index < 0 or self.trial["status"] != "saved" or self.trial.get("response"):
            return True
        self.save_late_response()
        if self.trial.get("response"):
            return True
        dialog = tk.Toplevel(self.window)
        dialog.title("Participant response required")
        dialog.transient(self.window)
        panel = ttk.Frame(dialog, padding=16)
        panel.pack()
        ttk.Label(panel, text="Did the participant report finding the target?").grid(row=0, columnspan=3)

        def choose(label):
            self.response.set(label)
            self.save_late_response()
            dialog.destroy()

        for column, label in enumerate(RESPONSES):
            ttk.Button(panel, text=label, command=lambda value=label: choose(value)).grid(row=1, column=column, padx=4)
        ttk.Button(panel, text="Cancel", command=dialog.destroy).grid(row=1, column=2, padx=4)
        dialog.wait_visibility()
        dialog.grab_set()
        self.window.wait_window(dialog)
        return bool(self.trial.get("response"))

    def skip(self):
        self.trial["status"] = "skipped"
        self.save()
        self.send("close")

    def finish_recording(self):
        traces = list(self.run_dir.glob("*.csv"))
        if len(traces) != 1:
            raise ValueError("Expected one raw trace in this trial's run directory.")
        start, end = trace_times(traces[0])
        target = trial_output_dir(self.session, self.trial, "traces") / f"{self.trial['run_id']}.csv"
        shutil.copyfile(traces[0], target)
        self.trial.update(status="partial" if self.trial.get("stop_reason") else "saved",
                          trace=target.relative_to(self.session).as_posix(),
                          start_ms=start, end_ms=end)
        self.selection.set(self.attempt_label(self.trial))
        self.save()

    def poll(self):
        try:
            if self.state in {"loading", "ready", "recording"}:
                viewer_log = self.run_dir / "viewer_console.log"
                if viewer_log.exists():
                    log = viewer_log.read_text(encoding="utf-8", errors="replace")
                    states = re.findall(r"XR session state change: '[^']+' -> '([^']+)'", log)
                    if self.state == "recording":
                        if not states or states[-1] == "FOCUSED":
                            self.focus_lost_at = None
                        elif self.focus_lost_at is None:
                            self.focus_lost_at = time.monotonic()
                        elif time.monotonic() - self.focus_lost_at >= 2:
                            self.trial["stop_reason"] = "headset_unfocused"
                            self.send("stop")
                    elif states and states[-1] == "FOCUSED":
                        self.state = "ready"
                        self.status.set(f"{self.trial['run_id']}: headset focused. Ask the participant to search for the "
                                        f"{self.trial['target']}, then start when ready.")
                    elif states:
                        self.state = "loading"
                        self.status.set(f"{self.trial['run_id']}: headset state {states[-1]}. Check SteamVR and put on the headset.")
            if self.pending:
                command, deadline = self.pending
                reply = self.control / "reply.txt"
                if reply.exists():
                    message = reply.read_text(encoding="ascii").strip()
                    reply.unlink()
                    self.pending = None
                    if command == "start":
                        self.state = "recording" if message == "Recording" else "ready"
                        self.status.set(message)
                    elif command == "stop" and message == "Saved":
                        try:
                            self.finish_recording()
                        finally:
                            self.send("close")
                    elif command == "close":
                        self.state = "closing"
                    else:
                        self.state = "ready"
                        self.status.set(message)
                elif time.monotonic() >= deadline:
                    self.status.set("Viewer did not acknowledge. Close its window to recover safely.")
            if self.process and self.process.poll() is not None:
                if self.trial["status"] == "launched":
                    if self.state == "recording" or (self.pending and self.pending[0] == "stop"):
                        self.trial.setdefault("stop_reason", "viewer_exited")
                        try:
                            self.finish_recording()
                        except (OSError, ValueError):
                            self.trial["status"] = "interrupted"
                            self.save()
                    else:
                        self.trial["status"] = "interrupted"
                        self.save()
                log = (self.run_dir / "launcher.log").read_text(encoding="utf-8", errors="replace")
                errors = [line.strip() for line in log.splitlines() if
                          re.search(r"\[FAIL\]|\[ERROR\]|XR_ERROR_|CategoryInfo|##  ERROR", line)]
                detail = f" {errors[-1]}" if errors else ""
                logs = self.run_dir.relative_to(self.session)
                self.status.set(f"{self.trial['run_id']}: {self.trial['status']}.{detail} Logs: {logs}.")
                self.process, self.pending, self.state = None, None, "idle"
                if self.relaunch_index is not None:
                    index, self.relaunch_index = self.relaunch_index, None
                    self.launch(index)
            if self.job and self.job.done():
                errors = self.job.result()
                self.job = None
                if errors:
                    error_log = self.session / "export_errors.log"
                    with error_log.open("a", encoding="utf-8") as log:
                        log.write("\n".join(errors) + "\n")
                    self.status.set(f"{len(errors)} export error(s). {errors[0]} See export_errors.log.")
                else:
                    self.status.set("Exports complete.")
        except (OSError, ValueError, RuntimeError) as error:
            self.status.set(str(error))
        self.refresh()
        self.window.after(100, self.poll)

    def export(self, kinds, bulk):
        attempts = self.saved_attempts() if bulk else [self.selected_attempt()]
        trials = [dict(t, id=self.attempt_id(t)) for t in attempts if t]
        if trials:
            self.job = self.worker.submit(self.export_trials, trials, kinds, bulk)
            self.status.set(f"Exporting {len(trials)} trial(s)...")
            self.refresh()

    def export_trials(self, trials, kinds, bulk):
        errors = []
        for trial in trials:
            for kind in kinds:
                try:
                    if kind == "replay":
                        export_replay(viewer_path(self.args.workspace), trial["model"], self.session / trial["trace"],
                                      trial_output_dir(self.session, trial, "replay"), trial["id"])
                    elif trial["status"] == "saved" and trial.get("response") and not trial.get("diagnostic"):
                        run_metrics(trial, self.session, self.args)
                    elif not bulk:
                        raise ValueError("Metrics are unavailable for partial or diagnostic trials.")
                except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
                    errors.append(f"{trial['id']} {kind}: {error}")
        if "metrics" in kinds:
            try:
                export_session_performance(self.session, self.plan)
            except (OSError, ValueError, KeyError) as error:
                errors.append(f"Performance summary: {error}")
        return errors

    def close(self):
        if self.process or self.job:
            self.status.set("Finish or skip the active trial and wait for exports before closing.")
            return
        self.worker.shutdown(wait=False)
        self.window.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--participant", required=True, help="Pseudonymous participant code")
    parser.add_argument("--mode", choices=("test", "experiment"), default="experiment")
    parser.add_argument("--eye-tracking", choices=("htc", "auto", "ext", "fb", "none"), default="htc")
    parser.add_argument("--include-b-ta", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--confirm-b-ta", action="store_true",
                        help="Include B TA in behavioral results after verifying that the mouse is absent")
    parser.add_argument("--workspace", type=lambda p: Path(p).resolve(), default=WORKSPACE,
                        help="ISIA106_2027 folder containing the WP1 and WP3 assets")
    parser.add_argument("--metrics-python", help="Optional Python executable with the CUDA AOI environment")
    parser.add_argument("--scene-config", type=lambda p: Path(p).resolve(), default=DEFAULT_SCENE_CONFIG)
    parser.add_argument("--annotations", type=lambda p: Path(p).resolve(), default=HERE / "local_annotations")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.participant):
        parser.error("Use letters, digits, underscores and hyphens in the participant code.")
    viewer = viewer_path(args.workspace)
    launcher = args.workspace / "WP3/EyeNavGS_Software/scripts/windows/record_vive_pro_eye.ps1"
    missing = [path for path in (viewer, launcher) if not path.is_file()]
    if args.mode == "experiment":
        missing.extend(missing_trial_inputs(args.workspace, SCENES))
    if missing:
        parser.error("Missing experiment files. Use --workspace to select the lab workspace:\n"
                     + "\n".join(f"  {path}" for path in missing))
    window = tk.Tk()
    Dashboard(window, args)
    window.mainloop()


if __name__ == "__main__":
    main()
