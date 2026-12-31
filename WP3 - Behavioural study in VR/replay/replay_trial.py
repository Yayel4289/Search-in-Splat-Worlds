"""Export an EyeNavGS trial replay without changing the raw CSV."""
import csv
import subprocess
import sys
import tempfile
from pathlib import Path


def export_replay(viewer, scene, trace, output, trial_id):
    output.mkdir(parents=True, exist_ok=True)
    tools = viewer.parents[2] / "utils/AddEyeGazeTracking/.venv/Scripts"
    ffmpeg = tools / "ffmpeg.exe"
    if not ffmpeg.is_file():
        raise RuntimeError(f"EyeNavGS FFmpeg is missing in {tools}.")
    exporter = Path(__file__).with_name("export_gaze_replay.py")
    with tempfile.TemporaryDirectory(prefix="replay-", dir=output) as temp:
        source = Path(temp) / f"{trial_id}.csv"
        write_replay_trace(trace, source)
        left, right = (Path(temp) / f"{trial_id}{eye}.mp4" for eye in ("left", "right"))
        merged = Path(temp) / f"{trial_id}_gaze_merged.mp4"
        with (output / f"{trial_id}_replay.log").open("w") as log:
            subprocess.run(
                [str(viewer), "-m", scene, "-in", str(source), "--iteration", "30000",
                 "--rendering-mode", "4", "--rendering-size", "720", "800"],
                cwd=viewer.parent, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=600,
            )
            subprocess.run(
                [sys.executable, str(exporter), "--csv", str(source), "--left", str(left),
                 "--right", str(right), "--output", str(merged), "--ffmpeg", str(ffmpeg)],
                stdout=log, stderr=subprocess.STDOUT, check=True, timeout=600,
            )
        if not merged.is_file() or not merged.stat().st_size:
            raise RuntimeError(f"No merged gaze replay. See {trial_id}_replay.log.")
        merged.replace(output / merged.name)


def write_replay_trace(trace, destination):
    """Match the viewer's 30 fps export clock while preserving stereo pairs."""
    with trace.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames
        rows = list(reader)
    if len(rows) < 4 or any(row["ViewIndex"] != str(i % 2) for i, row in enumerate(rows)):
        raise ValueError("Replay requires alternating left and right eye samples.")
    pairs = list(zip(rows[::2], rows[1::2]))
    times = [float(left["elapsed_ms"]) for left, _ in pairs]
    with destination.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        index = 0
        frame_count = max(2, round((times[-1] - times[0]) * .03) + 1)
        for frame in range(frame_count):
            position = times[0] + frame * (times[-1] - times[0]) / (frame_count - 1)
            while index + 1 < len(pairs) and abs(times[index + 1] - position) < abs(times[index] - position):
                index += 1
            # Keep the exported gaze timestamps on the same 30 fps grid as the two videos.
            pair = [dict(row) for row in pairs[index]]
            for row in pair:
                row["elapsed_ms"] = str(frame * 1000 / 30)
            writer.writerows(pair)
