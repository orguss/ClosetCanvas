import concurrent.futures
import json

import pytest

from app.services.pipeline import run_pipeline


def _item(i):
    return {"parent_asin": f"A{i}", "title": f"Item {i}", "images": []}


@pytest.fixture
def stub_dataset(monkeypatch, tmp_path):
    dataset_items = [_item(i) for i in range(5)]
    dataset_file = tmp_path / "dataset.json"
    dataset_file.write_text(json.dumps(dataset_items), encoding="utf-8")

    monkeypatch.setattr(
        "app.services.pipeline.download_dataset_file",
        lambda repo_id, filename, token: str(dataset_file),
    )

    def _process_items(items):
        return [
            {"parent_asin": item["parent_asin"], "image_text": "Bust 85"}
            for item in items
        ]

    def _process_size_charts(ocr_results, model):
        results = [
            {
                "parent_asin": r["parent_asin"],
                "name": "n",
                "image_url": "u",
                "gender": "None",
                "sizes": [{"size": "S"}],
            }
            for r in ocr_results
        ]
        return results, ["ok"] * len(ocr_results)

    monkeypatch.setattr("app.services.pipeline.process_items", _process_items)
    monkeypatch.setattr(
        "app.services.pipeline.process_size_charts", _process_size_charts
    )
    return dataset_items


def test_rejects_non_positive_batch_size(stub_dataset):
    with pytest.raises(ValueError):
        run_pipeline(total_items=5, batch_size=0, output=None)


def test_returns_all_results_without_writing_when_output_is_none(
    stub_dataset, tmp_path
):
    results = run_pipeline(total_items=5, batch_size=2, output=None)

    assert len(results) == 5
    assert list((tmp_path).iterdir()) == [tmp_path / "dataset.json"]


def test_appends_results_incrementally_across_batches(stub_dataset, tmp_path):
    output = tmp_path / "out.jsonl"

    results = run_pipeline(total_items=5, batch_size=2, output=str(output))

    assert len(results) == 5
    lines = output.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 5
    assert {json.loads(line)["parent_asin"] for line in lines} == {
        f"A{i}" for i in range(5)
    }


def test_overwrite_discards_existing_output_before_run(stub_dataset, tmp_path):
    output = tmp_path / "out.jsonl"
    output.write_text(json.dumps({"parent_asin": "STALE"}) + "\n", encoding="utf-8")

    run_pipeline(total_items=5, batch_size=2, output=str(output), overwrite=True)

    lines = output.read_text(encoding="utf-8").strip().splitlines()
    assert all(json.loads(line)["parent_asin"] != "STALE" for line in lines)


def test_reruns_append_onto_existing_output(stub_dataset, tmp_path):
    output = tmp_path / "out.jsonl"

    run_pipeline(total_items=5, batch_size=2, output=str(output))
    run_pipeline(total_items=5, batch_size=2, output=str(output))

    lines = output.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 10  # append-only: no dedup across runs


def test_batch_error_propagates_out_of_run_pipeline(stub_dataset, monkeypatch):
    """An exception raised out of process_size_charts itself (e.g. an unexpected bug)
    must surface out of run_pipeline so the caller (JobManager) marks the job failed,
    instead of run_pipeline silently returning partial/empty results as success.
    """

    def _process_size_charts(ocr_results, model):
        raise RuntimeError("boom")

    monkeypatch.setattr(
        "app.services.pipeline.process_size_charts", _process_size_charts
    )

    with pytest.raises(RuntimeError, match="boom"):
        run_pipeline(total_items=5, batch_size=2, output=None)


def test_run_fails_when_every_item_fails_systemically_across_batches(
    stub_dataset, monkeypatch
):
    """The systemic-failure decision must be made once per run, across every batch -
    not per batch. A single item raising llm_error should not fail the run just
    because batch_size happens to be small enough to put that item alone in its
    own batch; only every item across the whole run failing should.
    """

    def _process_size_charts(ocr_results, model):
        return [], ["llm_error" for _ in ocr_results]

    monkeypatch.setattr(
        "app.services.pipeline.process_size_charts", _process_size_charts
    )

    with pytest.raises(RuntimeError, match="llm_error"):
        run_pipeline(total_items=5, batch_size=1, output=None)


def test_run_does_not_fail_when_only_some_batches_fail_systemically(
    stub_dataset, monkeypatch
):
    call_count = 0

    def _process_size_charts(ocr_results, model):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return [], ["llm_error" for _ in ocr_results]
        return [
            {
                "parent_asin": r["parent_asin"],
                "name": "n",
                "image_url": "u",
                "gender": "None",
                "sizes": [{"size": "S"}],
            }
            for r in ocr_results
        ], ["ok" for _ in ocr_results]

    monkeypatch.setattr(
        "app.services.pipeline.process_size_charts", _process_size_charts
    )

    results = run_pipeline(total_items=5, batch_size=1, output=None)

    assert len(results) == 4


def test_output_is_written_incrementally_not_only_at_the_end(stub_dataset, tmp_path):
    """Guards against saving being collapsed into one write after the whole run
    finishes: each batch's results must already be on disk by the time that batch's
    progress_callback fires, not just once the final batch completes.
    """
    output = tmp_path / "out.jsonl"
    line_counts_during_run = []

    def on_progress(batch, total):
        lines = (
            output.read_text(encoding="utf-8").splitlines() if output.exists() else []
        )
        line_counts_during_run.append(len(lines))

    run_pipeline(
        total_items=5,
        batch_size=2,
        output=str(output),
        progress_callback=on_progress,
    )

    # 5 items in batches of 2 -> batches of size 2, 2, 1; each batch's lines must be
    # on disk by its own callback, so the running count grows batch by batch instead
    # of jumping from 0 straight to 5 on the last callback.
    assert line_counts_during_run == [2, 4, 5]


def test_total_batches_reflects_actual_dataset_size_not_requested_total(
    stub_dataset, tmp_path
):
    """The dataset stub only has 5 items; total_items is a request ceiling, not a
    guarantee of how many items exist. total_batches must be computed from how many
    items were actually loaded, not from the (possibly much larger) total_items asked
    for - otherwise progress reporting (and total_batches-dependent logic) is wrong.
    """
    calls = []

    run_pipeline(
        total_items=1000,
        batch_size=2,
        output=None,
        progress_callback=lambda batch, total: calls.append((batch, total)),
    )

    assert calls == [(1, 3), (2, 3), (3, 3)]


def test_size_standardization_runs_on_a_single_background_worker(
    stub_dataset, monkeypatch
):
    """PaddleOCR (used by the real process_items, not this stub) is not thread-safe,
    so size-standardization batches must run on exactly one background worker - a
    higher worker count would let multiple batches' LLM calls overlap, which is
    harmless on its own, but signals the single-worker invariant the OCR side
    depends on has been lost.
    """
    captured_kwargs = {}

    class _CapturingExecutor(concurrent.futures.ThreadPoolExecutor):
        def __init__(self, *args, **kwargs):
            captured_kwargs.update(kwargs)
            captured_kwargs["args"] = args
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(
        "app.services.pipeline.concurrent.futures.ThreadPoolExecutor",
        _CapturingExecutor,
    )

    run_pipeline(total_items=5, batch_size=2, output=None)

    max_workers = captured_kwargs.get("max_workers")
    if max_workers is None and captured_kwargs.get("args"):
        max_workers = captured_kwargs["args"][0]
    assert max_workers == 1


def test_progress_callback_fires_once_per_batch_in_order(stub_dataset):
    calls = []

    run_pipeline(
        total_items=5,
        batch_size=2,
        output=None,
        progress_callback=lambda batch, total: calls.append((batch, total)),
    )

    assert calls == [(1, 3), (2, 3), (3, 3)]
