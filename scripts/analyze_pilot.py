"""Analyse the pilot evaluation log (method: docs/evaluation.md).

Reads ``rounds.jsonl`` and ``surveys.jsonl`` and reports, per arm:
  - survey score (primary): mean with bootstrap CI, learned minus random
  - rounds to settle, among sessions that settled (secondary)
  - repeat share after round 1 (secondary)
  - no-change rate (secondary; anchored, see the protocol)
Holm correction covers the set of comparisons.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import typer

from closet_canvas.evaluation.domain.statistics import holm_adjust

app = typer.Typer(add_completion=False)
ARMS = ("learned", "random")
BOOTSTRAP = 10_000


@dataclass(frozen=True, slots=True)
class Comparison:
    outcome: str
    learned_mean: float
    random_mean: float
    difference: float
    ci_low: float
    ci_high: float
    p_value: float
    n_learned: int
    n_random: int


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def session_outcomes(rounds: list[dict]) -> dict[str, dict]:
    """Collapse round records into one outcome row per session hash.

    A round can be logged twice when the server fails between writing the log
    and recording the round; only the first record of each round is kept.
    """
    sessions: dict[str, dict] = {}
    seen: set[tuple[str, int]] = set()
    for record in rounds:
        if record.get("record_type") != "round":
            continue
        key = (record["session_hash"], record["round"])
        if key in seen:
            continue
        seen.add(key)
        row = sessions.setdefault(
            record["session_hash"],
            {"arm": record["arm"], "rounds": [], "settled_at": None},
        )
        row["rounds"].append(record)
    for row in sessions.values():
        streak = 0
        for record in sorted(row["rounds"], key=lambda item: item["round"]):
            streak = streak + 1 if record["no_change"] else 0
            if streak >= 2 and row["settled_at"] is None:
                row["settled_at"] = record["round"]
    return sessions


def repeat_share(rows: list[dict]) -> float | None:
    slots = repeats = 0
    for record in rows:
        if record["round"] == 1:
            continue
        slots += len(record["displayed_product_ids"])
        repeats += record["repeat_count"]
    return repeats / slots if slots else None


def bootstrap_difference(
    learned: np.ndarray,
    random_: np.ndarray,
    rng: np.random.Generator,
) -> tuple[float, float, float, float]:
    """Mean difference (learned minus random) with a percentile CI and a two-sided p."""
    observed = float(learned.mean() - random_.mean())
    draws = np.empty(BOOTSTRAP)
    for index in range(BOOTSTRAP):
        draws[index] = (
            rng.choice(learned, size=learned.size).mean()
            - rng.choice(random_, size=random_.size).mean()
        )
    low, high = np.percentile(draws, [2.5, 97.5])
    p = 2 * min((draws <= 0).mean(), (draws >= 0).mean())
    return observed, float(low), float(high), float(min(1.0, p))


def compare(
    outcome: str,
    values: dict[str, list[float]],
    seed: int,
    first: str = "learned",
    second: str = "random",
) -> Comparison | None:
    """Compare two groups as first minus second. Defaults to the pilot arms."""
    learned = np.asarray(values[first], dtype=float)
    random_ = np.asarray(values[second], dtype=float)
    if learned.size < 2 or random_.size < 2:
        return None
    rng = np.random.default_rng(seed)
    observed, low, high, p = bootstrap_difference(learned, random_, rng)
    return Comparison(
        outcome=outcome,
        learned_mean=float(learned.mean()),
        random_mean=float(random_.mean()),
        difference=observed,
        ci_low=low,
        ci_high=high,
        p_value=p,
        n_learned=int(learned.size),
        n_random=int(random_.size),
    )


def carryover_share(rows: list[dict]) -> float | None:
    """Share of rounds whose displayed set holds last round's top-ranked product.

    A log-only retention proxy: high values mean the user keeps seeing the product
    they ranked first. The first round has no previous round and is skipped.
    """
    ordered = sorted(rows, key=lambda item: item["round"])
    hits = [
        previous["ranked_product_ids"][0] in current["displayed_product_ids"]
        for previous, current in zip(ordered, ordered[1:], strict=False)
        if previous["ranked_product_ids"]
    ]
    return sum(hits) / len(hits) if hits else None


def parse_timestamp(value: str) -> datetime:
    """Parse an ISO 8601 timestamp that carries a UTC offset (``Z`` or ``+00:00``)."""
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError(f"timestamp needs a UTC offset: {value!r}")
    return parsed


def before_cutoff(record: dict, since: datetime | None) -> bool:
    """True when the record predates the pilot-start cutoff and must be excluded.

    A record without a timestamp cannot be placed after the cutoff, so it is excluded.
    """
    if since is None:
        return False
    timestamp = record.get("timestamp")
    return timestamp is None or parse_timestamp(timestamp) < since


def analyse(evaluation_dir: Path, seed: int = 0, since: str | None = None) -> dict:
    """Summarise the pilot. Rows with a timestamp before ``since`` are excluded.

    ``since`` is the pilot-start cutoff, an ISO timestamp with a UTC offset.
    Dev rows predate it and are dropped.
    """
    cutoff = None if since is None else parse_timestamp(since)
    rounds = [
        r
        for r in read_jsonl(evaluation_dir / "rounds.jsonl")
        if not before_cutoff(r, cutoff)
    ]
    surveys = [
        s
        for s in read_jsonl(evaluation_dir / "surveys.jsonl")
        if not before_cutoff(s, cutoff)
    ]
    sessions = session_outcomes(rounds)

    survey = {arm: [s["score"] for s in surveys if s["arm"] == arm] for arm in ARMS}
    settle = {arm: [] for arm in ARMS}
    repeats = {arm: [] for arm in ARMS}
    no_change = {arm: [] for arm in ARMS}
    for row in sessions.values():
        arm = row["arm"]
        if row["settled_at"] is not None:
            settle[arm].append(float(row["settled_at"]))
        share = repeat_share(row["rounds"])
        if share is not None:
            repeats[arm].append(share)
        if row["rounds"]:
            no_change[arm].append(
                sum(r["no_change"] for r in row["rounds"]) / len(row["rounds"])
            )

    carryover = {arm: [] for arm in ARMS}
    display = {"model": [], "random": []}
    display_no_change = {"model": [], "random": []}
    display_settle = {"model": [], "random": []}
    for row in sessions.values():
        share = carryover_share(row["rounds"])
        if share is not None:
            carryover[row["arm"]].append(share)
        # The random arm's "model order" is already a uniform draw, so shuffling it
        # changes nothing: the display-order contrast exists in the learned arm only.
        if not row["rounds"] or row["arm"] != "learned":
            continue
        order = row["rounds"][0].get("display_order", "model")
        if order not in display:
            continue
        rate = sum(r["no_change"] for r in row["rounds"]) / len(row["rounds"])
        display_no_change[order].append(rate)
        if row["settled_at"] is not None:
            display_settle[order].append(float(row["settled_at"]))

    comparisons = [
        compare("survey_score", survey, seed),
        compare("rounds_to_settle", settle, seed),
        compare("repeat_share", repeats, seed),
        compare("no_change_rate", no_change, seed),
        compare("favourite_carryover", carryover, seed),
    ]
    # Display order is a separate split from arm: it is compared within the log only.
    display_comparisons = [
        compare("display_no_change_rate", display_no_change, seed, "random", "model"),
        compare("display_rounds_to_settle", display_settle, seed, "random", "model"),
    ]
    names = [
        "survey_score",
        "rounds_to_settle",
        "repeat_share",
        "no_change_rate",
        "favourite_carryover",
    ]
    present = [c for c in comparisons if c is not None]
    present += [c for c in display_comparisons if c is not None]
    adjusted = holm_adjust([c.p_value for c in present]).tolist() if present else []
    return {
        "since": since,
        "sessions": len(sessions),
        "surveys": len(surveys),
        "comparisons": [
            {**asdict(c), "p_holm": p} for c, p in zip(present, adjusted, strict=True)
        ],
        "skipped": [
            name
            for name, c in zip(
                names + ["display_no_change_rate", "display_rounds_to_settle"],
                comparisons + display_comparisons,
                strict=True,
            )
            if c is None
        ],
    }


@app.command()
def main(
    evaluation_dir: Path = Path("data/local/evaluation"),
    output: Path | None = None,
    since: str | None = typer.Option(
        None, help="Pilot-start cutoff, ISO timestamp. Earlier rows are excluded."
    ),
) -> None:
    result = analyse(evaluation_dir, since=since)
    text = json.dumps(result, indent=2)
    if output is not None:
        output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    app()
