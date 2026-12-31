"""Merge EyeNavGS eye videos and draw the orange gaze marker."""
import argparse
import csv
import math
import re
import subprocess
from contextlib import ExitStack


def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def rotate(q, vector):
    norm = math.sqrt(sum(x*x for x in q))
    x, y, z, w = (v/norm for v in q)
    axis = (x, y, z)
    t = tuple(2*v for v in cross(axis, vector))
    return tuple(a + w*b + c for a, b, c in zip(vector, t, cross(axis, t)))


def pixel(row, width, height):
    if row.get("GazeValid", "0").lower() not in ("1", "true"):
        return None
    try:
        camera = [float(row["Quaternion"+axis]) for axis in "XYZW"]
        gaze = [float(row["GazeQ"+axis]) for axis in "XYZW"]
        left, right, down, up = (float(row[f"FOV{i}"]) for i in range(1, 5))
        x, y, z = rotate([-camera[0], -camera[1], -camera[2], camera[3]], rotate(gaze, (0, 0, -1)))
        if z >= -1e-9:
            return None
        tl, tr, td, tu = (math.tan(abs(a)) for a in (left, right, down, up))
        focal = height / (2 * math.tan((up-down)/2))
        px = width * tl/(tl+tr) + focal*x/-z
        py = height * tu/(td+tu) - focal*y/-z
        return (int(px), int(py)) if 0 <= px < width and 0 <= py < height else None
    except (ValueError, KeyError, ZeroDivisionError, OverflowError):
        return None


def mark(frame, center, width, height):
    if center is None:
        return frame
    frame = bytearray(frame)
    x, y = center
    radius = max(6, min(width, height)//30)
    color = bytes((255, 153, 84))
    for line in range(max(0, y-radius), min(height, y+radius+1)):
        intervals = [(x-radius, x+radius+1)] if abs(line-y) >= radius-2 else [
            (x-radius, x-radius+3), (x+radius-2, x+radius+1)]
        for start, end in intervals:
            start, end = max(0, start), min(width, end)
            if start < end:
                offset = (line*width+start)*3
                frame[offset:offset+(end-start)*3] = color*(end-start)
    return frame


def shape(ffmpeg, path):
    probe = subprocess.run([ffmpeg, "-hide_banner", "-i", path], capture_output=True, text=True)
    stream = next((line for line in probe.stderr.splitlines() if "Video:" in line), "")
    size = re.search(r"\b(\d{2,5})x(\d{2,5})\b", stream)
    if not size:
        raise ValueError(f"Cannot determine the eye video dimensions: {path}")
    return tuple(map(int, size.groups()))


def export(ffmpeg, trace, left, right, output):
    width, height = shape(ffmpeg, left)
    if (width, height) != shape(ffmpeg, right):
        raise ValueError("Eye video sizes do not match.")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with open(trace, newline="", encoding="utf-8-sig") as file, ExitStack() as stack:
        frames = csv.DictReader(file)
        eyes = [stack.enter_context(subprocess.Popen(
            [ffmpeg, "-v", "error", "-threads", "2", "-i", eye, "-an", "-f", "rawvideo",
             "-pix_fmt", "rgb24", "-threads", "1", "-"], stdout=subprocess.PIPE, creationflags=flags,
        )) for eye in (left, right)]
        writer = stack.enter_context(subprocess.Popen(
            [ffmpeg, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{2*width}x{height}", "-r", "30", "-i", "-", "-an", "-c:v", "libx264",
             "-threads", "4", "-preset", "fast", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", output], stdin=subprocess.PIPE, creationflags=flags,
        ))
        stride = width*3
        count = 0
        try:
            while True:
                first = next(frames, None)
                if first is None:
                    break
                second = next(frames, None)
                if first["ViewIndex"] != "0" or second is None or second["ViewIndex"] != "1":
                    raise ValueError("Expected complete stereo trace pairs.")
                pair = []
                for process, row in zip(eyes, (first, second)):
                    frame = process.stdout.read(stride*height)
                    if len(frame) != stride*height:
                        raise ValueError(f"Eye video ended before trace pair {count + 1}.")
                    pair.append(mark(frame, pixel(row, width, height), width, height))
                merged = bytearray(stride*height*2)
                for pos in range(0, stride*height, stride):
                    merged[2*pos:2*pos+stride] = pair[0][pos:pos+stride]
                    merged[2*pos+stride:2*(pos+stride)] = pair[1][pos:pos+stride]
                writer.stdin.write(merged)
                count += 1
            if count == 0:
                raise ValueError("Empty stereo replay.")
            writer.stdin.close()
            if writer.wait() != 0:
                raise RuntimeError("FFmpeg could not save the merged gaze replay.")
        finally:
            for process in [*eyes, writer]:
                if process.poll() is None:
                    process.kill()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ffmpeg", "csv", "left", "right", "output"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    export(args.ffmpeg, args.csv, args.left, args.right, args.output)
