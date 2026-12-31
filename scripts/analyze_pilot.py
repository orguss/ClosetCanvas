"""Analyse the pilot sessions (method: docs/evaluation.md).

Reads ranked rounds and survey scores from CC_DATABASE_URL and reports, per arm:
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

from closet_canvas.evaluation import holm_adjust
from closet_canvas.platform import DatabaseSettings, connect
from closet_canvas.recommendation import read_rounds, read_surveys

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


def session_outcomes(rounds: list[dict]) -> dict[str, dict]:
    """Collapse round records into one outcome row per session."""
    sessions: dict[str, dict] = {}
    for record in rounds:
        row = sessions.setdefault(
            record["session_id"],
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
    """Share of slots after round 1 that show a product the session has seen."""
    seen: set[str] = set()
    slots = repeats = 0
    for record in sorted(rows, key=lambda item: item["round"]):
        displayed = record["displayed_product_ids"]
        if record["round"] > 1:
            slots += len(displayed)
            repeats += sum(product_id in seen for product_id in displayed)
        seen.update(displayed)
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

    A retention proxy: high values mean the user keeps seeing the product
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


def analyse(
    rounds: list[dict], surveys: list[dict], seed: int = 0, since: str | None = None
) -> dict:
    """Summarise the pilot. Rows with a timestamp before ``since`` are excluded.

    ``since`` is the pilot-start cutoff, an ISO timestamp with a UTC offset.
    Dev rows predate it and are dropped.
    """
    if since is not None:
        cutoff = parse_timestamp(since)
        rounds = [r for r in rounds if r["timestamp"] >= cutoff]
        surveys = [s for s in surveys if s["timestamp"] >= cutoff]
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
        order = row["rounds"][0]["display_order"]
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
    # Display order is a separate split from arm.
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
    output: Path | None = None,
    since: str | None = typer.Option(
        None, help="Pilot-start cutoff, ISO timestamp. Earlier rows are excluded."
    ),
) -> None:
    engine = connect(DatabaseSettings().database_url)
    result = analyse(read_rounds(engine), read_surveys(engine), since=since)
    text = json.dumps(result, indent=2)
    if output is not None:
        output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    app()
