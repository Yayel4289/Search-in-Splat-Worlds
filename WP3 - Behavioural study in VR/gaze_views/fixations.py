"""Angular I-VT shared by the replay and the behavioural analysis."""

import math


def fixation_runs(samples, velocity_deg_s, minimum_ms, max_gap_ms):
    """Yield (segment, samples) for consecutive low-speed intervals.

    Samples are (index, time_ms, unit_direction). Gaps in the original sample
    indices, nonpositive steps and long intervals start a new segment.
    """
    run = []
    segment = 0
    for previous, current in zip(samples, samples[1:]):
        index, time, direction = current
        old_index, old_time, old_direction = previous
        dt = time - old_time
        gap = index != old_index + 1 or not 0 < dt <= max_gap_ms
        if not gap:
            dot = sum(a * b for a, b in zip(old_direction, direction))
            angle = math.degrees(math.acos(max(-1.0, min(1.0, dot))))
            if angle * 1000 / dt <= velocity_deg_s:
                if not run:
                    run.append(previous)
                run.append(current)
                continue
        if run and run[-1][1] - run[0][1] >= minimum_ms:
            yield segment, run
        run = []
        if gap:
            segment += 1
    if run and run[-1][1] - run[0][1] >= minimum_ms:
        yield segment, run
