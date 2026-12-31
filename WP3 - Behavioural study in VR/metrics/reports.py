"""Condition summaries and paired bootstrap intervals for experimental trials."""

import random
from collections import Counter, defaultdict
from statistics import mean, quantiles

ATTENTION_FIELDS = ("ttff_ms", "dwell_ms", "fixations_before_target", "verification_ms")
TRIAL_FIELDS = ("trial_id", "layout", "condition", "mode", "pose", "target_id")

MEASURES = ("correct", "rt_ms", "ttff_ms", "dwell_ms", "fixations_before_target", "verification_ms",
            "stationary_entropy_bits", "transition_entropy_bits", "revisits")


def participant_means(rows, measure):
    grouped = defaultdict(list)
    for row in rows:
        if row[measure] is not None:
            grouped[row["participant"]].append(row[measure])
    return {participant: mean(values) for participant, values in grouped.items()}


def interval(values, rng, reps):
    if len(values) < 2:
        return None, None
    means = [mean(rng.choices(values, k=len(values))) for _ in range(reps)]
    lower, *_, upper = quantiles(means, n=40, method="inclusive")
    return lower, upper


def condition_reports(metrics, settings):
    conditions = {(present, clutter): [] for present in (True, False) for clutter in ("low", "high")}
    outcomes = ("hit", "miss", "false_alarm", "correct_rejection", "timeout", "unavailable")
    for row in metrics:
        if row["kind"] == "experiment":
            conditions[row["target_present"], row["clutter"]].append(row)
    if not any(conditions.values()):
        return {}
    rng = random.Random(settings["seed"])
    reps = settings["bootstrap_reps"]
    summaries, contrasts, means = [], [], {}
    for (present, clutter), rows in conditions.items():
        counts = Counter(row["outcome"] for row in rows)
        for measure in MEASURES:
            by_participant = participant_means(rows, measure)
            means[present, clutter, measure] = by_participant
            values = list(by_participant.values())
            low, high = interval(values, rng, reps)
            summaries.append(dict(
                condition="TP" if present else "TA", clutter=clutter, measure=measure,
                trials=len(rows), trials_with_value=sum(row[measure] is not None for row in rows),
                participants_with_value=len(values), mean=mean(values) if values else None,
                ci_low=low, ci_high=high, **{key: counts[key] for key in outcomes},
            ))
    for name, first, second in (
        ("TP_minus_TA_low", (True, "low"), (False, "low")),
        ("TP_minus_TA_high", (True, "high"), (False, "high")),
        ("high_minus_low_TP", (True, "high"), (True, "low")),
        ("high_minus_low_TA", (False, "high"), (False, "low")),
    ):
        for measure in MEASURES:
            a, b = means[*first, measure], means[*second, measure]
            values = [a[participant] - b[participant] for participant in sorted(a.keys() & b.keys())]
            low, high = interval(values, rng, reps)
            contrasts.append(dict(contrast=name, measure=measure, paired_participants=len(values),
                                  mean_difference=mean(values) if values else None,
                                  ci_low=low, ci_high=high))
    return {"condition_metrics": summaries, "condition_contrasts": contrasts}
