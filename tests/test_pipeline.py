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
    monkeypatch.setattr(
        "app.services.pipeline.create_embeddings",
        lambda items, **kwargs: [
            {
                **item,
                "embedding": [0.1] * kwargs["dimensions"],
                "embedding_dimensions": kwargs["dimensions"],
            }
            for item in items
        ],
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
    def _process_size_charts(ocr_results, model):
        raise RuntimeError("Unexpected size-chart processing failure")

    monkeypatch.setattr(
        "app.services.pipeline.process_size_charts", _process_size_charts
    )

    with pytest.raises(RuntimeError, match="Unexpected size-chart processing failure"):
        run_pipeline(total_items=5, batch_size=2, output=None)


def test_run_fails_when_every_item_fails_systemically_across_batches(
    stub_dataset, monkeypatch
):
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


def test_output_is_written_incrementally_not_only_at_the_end(
    stub_dataset, monkeypatch, tmp_path
):
    output = tmp_path / "out.jsonl"
    lines_on_disk_at_each_ocr = []

    def _process_items(items):
        lines_on_disk_at_each_ocr.append(
            len(output.read_text(encoding="utf-8").splitlines())
            if output.exists()
            else 0
        )
        return [
            {"parent_asin": item["parent_asin"], "image_text": "Bust 85"}
            for item in items
        ]

    monkeypatch.setattr("app.services.pipeline.process_items", _process_items)

    run_pipeline(total_items=5, batch_size=2, output=str(output))

    # Batch N is saved after batch N+1's OCR, so batch 3's OCR is the first to see
    # batch 1's two lines.
    assert lines_on_disk_at_each_ocr == [0, 0, 2]


def test_total_batches_reflects_actual_dataset_size_not_requested_total(
    stub_dataset, tmp_path
):
    calls = []

    run_pipeline(
        total_items=1000,
        batch_size=2,
        output=None,
        progress_callback=lambda batch, total: calls.append((batch, total)),
    )

    assert calls == [(1, 3), (2, 3), (3, 3)]


def test_progress_callback_fires_once_per_batch_in_order(stub_dataset):
    calls = []

    run_pipeline(
        total_items=5,
        batch_size=2,
        output=None,
        progress_callback=lambda batch, total: calls.append((batch, total)),
    )

    assert calls == [(1, 3), (2, 3), (3, 3)]


def test_embeddings_are_added_before_results_are_returned(stub_dataset):
    results = run_pipeline(
        total_items=1,
        batch_size=1,
        output=None,
        embedding_dimensions=128,
    )

    assert len(results) == 1
    assert len(results[0]["embedding"]) == 128
    assert results[0]["embedding_dimensions"] == 128


def test_pipeline_can_create_embedding_graph(stub_dataset, monkeypatch, tmp_path):
    graph_path = tmp_path / "embedding-map.png"
    calls = []
    monkeypatch.setattr(
        "app.services.pipeline.create_embedding_graph_from_records",
        lambda records, output, **kwargs: calls.append((records, output, kwargs)),
    )

    run_pipeline(
        total_items=1,
        batch_size=1,
        output=None,
        embedding_graph_output=str(graph_path),
    )

    assert calls[0][1] == str(graph_path)
    assert calls[0][2]["max_labels"] == 100
