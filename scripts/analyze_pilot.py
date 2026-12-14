"""Analyse the pilot evaluation log (pre-registered in docs/pilot-protocol.md).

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
from pathlib import Path

import numpy as np
import typer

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
    """Collapse round records into one outcome row per session hash."""
    sessions: dict[str, dict] = {}
    for record in rounds:
        if record.get("record_type") != "round":
            continue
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


def holm(p_values: list[float]) -> list[float]:
    """Holm step-down adjustment, returned in the input order."""
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values))
    running = 0.0
    m = len(p_values)
    for rank, index in enumerate(order):
        running = max(running, (m - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def compare(
    outcome: str, values: dict[str, list[float]], seed: int
) -> Comparison | None:
    learned = np.asarray(values["learned"], dtype=float)
    random_ = np.asarray(values["random"], dtype=float)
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


def analyse(evaluation_dir: Path, seed: int = 0) -> dict:
    sessions = session_outcomes(read_jsonl(evaluation_dir / "rounds.jsonl"))
    surveys = read_jsonl(evaluation_dir / "surveys.jsonl")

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

    comparisons = [
        compare("survey_score", survey, seed),
        compare("rounds_to_settle", settle, seed),
        compare("repeat_share", repeats, seed),
        compare("no_change_rate", no_change, seed),
    ]
    present = [c for c in comparisons if c is not None]
    adjusted = holm([c.p_value for c in present])
    return {
        "sessions": len(sessions),
        "surveys": len(surveys),
        "comparisons": [
            {**asdict(c), "p_holm": p} for c, p in zip(present, adjusted, strict=True)
        ],
        "skipped": [
            name
            for name, c in zip(
                ["survey_score", "rounds_to_settle", "repeat_share", "no_change_rate"],
                comparisons,
                strict=True,
            )
            if c is None
        ],
    }


@app.command()
def main(
    evaluation_dir: Path = Path("data/local/evaluation"),
    output: Path | None = None,
) -> None:
    result = analyse(evaluation_dir)
    text = json.dumps(result, indent=2)
    if output is not None:
        output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    app()
