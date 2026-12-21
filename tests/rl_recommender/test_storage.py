"""Tests for recommender storage."""

from dataclasses import replace
from datetime import UTC, datetime

import numpy as np
import pytest

from closet_canvas.rl_recommender.config import StorageConfig
from closet_canvas.rl_recommender.storage import (
    RECOMMENDATIONS_RECORD_TYPE,
    RecommenderStorage,
)
from closet_canvas.rl_recommender.types import (
    Interaction,
    PolicyDecision,
    RankingFeedback,
    RecommendationItem,
    RecommendationSlate,
    UserPreferenceState,
)


@pytest.fixture
def storage(tmp_path):
    config = StorageConfig(directory=tmp_path)
    return RecommenderStorage(config)


@pytest.fixture
def timestamp():
    return datetime(2026, 11, 25, 12, 0, tzinfo=UTC)


@pytest.fixture
def preference_state(timestamp):
    return UserPreferenceState(
        user_id="user-1",
        preference=(0.2, 0.4, 0.6),
        interaction_count=5,
        updated_at=timestamp,
    )


@pytest.fixture
def recommendation_slate(timestamp):
    return RecommendationSlate(
        recommendation_id="recommendation-1",
        user_id="user-1",
        items=(
            RecommendationItem(product_id="product-1", position=0),
            RecommendationItem(product_id="product-2", position=1),
        ),
        policy_name="linucb",
        policy_version="1.0",
        decisions=(
            PolicyDecision(
                product_id="product-1",
                position=0,
                expected_reward=0.8,
                uncertainty=0.2,
                selection_probability=1.0,
            ),
            PolicyDecision(
                product_id="product-2",
                position=1,
                expected_reward=0.6,
                uncertainty=0.1,
                selection_probability=0.0,
            ),
        ),
        created_at=timestamp,
    )


@pytest.fixture
def interaction(timestamp):
    return Interaction(
        recommendation_id="recommendation-1",
        user_id="user-1",
        displayed_product_ids=("product-1", "product-2"),
        policy_name="linucb",
        policy_version="1.0",
        displayed_at=timestamp,
    )


@pytest.fixture
def ranking_feedback(timestamp):
    return RankingFeedback(
        recommendation_id="recommendation-1",
        user_id="user-1",
        ranked_product_ids=("product-2", "product-1"),
        submitted_at=timestamp,
    )


class TestStorageInitialization:
    def test_default_initialization(self):
        storage = RecommenderStorage()

        assert storage.config == StorageConfig()
        assert storage.directory == StorageConfig().directory

    def test_custom_directory(self, tmp_path):
        storage = RecommenderStorage(StorageConfig(directory=tmp_path))

        assert storage.directory == tmp_path

    def test_directory_is_not_created_during_initialization(
        self,
        tmp_path,
    ):
        directory = tmp_path / "storage"

        RecommenderStorage(StorageConfig(directory=directory))

        assert not directory.exists()


class TestRecordPaths:
    def test_record_path_is_deterministic(self, storage):
        first = storage.record_path("preferences", "user-1")
        second = storage.record_path("preferences", "user-1")

        assert first == second

    def test_different_identifiers_have_different_paths(self, storage):
        first = storage.record_path("preferences", "user-1")
        second = storage.record_path("preferences", "user-2")

        assert first != second

    def test_identifier_cannot_escape_storage_directory(self, storage):
        path = storage.record_path(
            "preferences",
            "../../outside",
        )

        assert path.parent == storage.directory / "preferences"
        assert path.suffix == ".json"

    def test_invalid_record_type(self, storage):
        with pytest.raises(ValueError):
            storage.record_path("unknown", "user-1")

    @pytest.mark.parametrize("identifier", ["", " ", None, 123])
    def test_invalid_identifier(self, storage, identifier):
        with pytest.raises(ValueError):
            storage.record_path("preferences", identifier)


class TestPreferenceStorage:
    def test_save_and_load_preference_state(
        self,
        storage,
        preference_state,
    ):
        storage.save_preference_state(preference_state)

        loaded = storage.load_preference_state("user-1")

        assert loaded == preference_state

    def test_missing_preference_state_returns_none(self, storage):
        assert storage.load_preference_state("missing-user") is None

    def test_saving_updated_preference_state_replaces_previous_state(
        self,
        storage,
        preference_state,
        timestamp,
    ):
        storage.save_preference_state(preference_state)

        updated_state = UserPreferenceState(
            user_id="user-1",
            preference=(0.8, 0.6, 0.4),
            interaction_count=6,
            updated_at=timestamp,
        )

        storage.save_preference_state(updated_state)

        loaded = storage.load_preference_state("user-1")

        assert loaded == updated_state

    def test_preference_state_is_isolated_by_user(
        self,
        storage,
        preference_state,
        timestamp,
    ):
        second_state = UserPreferenceState(
            user_id="user-2",
            preference=(0.1, 0.3, 0.5),
            interaction_count=2,
            updated_at=timestamp,
        )

        storage.save_preference_state(preference_state)
        storage.save_preference_state(second_state)

        assert storage.load_preference_state("user-1") == preference_state
        assert storage.load_preference_state("user-2") == second_state

    def test_rejects_wrong_state_type(self, storage):
        with pytest.raises(TypeError):
            storage.save_preference_state({"user_id": "user-1"})


class TestRecommendationStorage:
    def test_save_and_load_recommendation_slate(
        self,
        storage,
        recommendation_slate,
    ):
        storage.save_recommendation_slate(recommendation_slate)

        loaded = storage.load_recommendation_slate("recommendation-1")

        assert loaded == recommendation_slate

    def test_round_trips_slate_temperature(
        self,
        storage,
        recommendation_slate,
    ):
        storage.save_recommendation_slate(
            replace(recommendation_slate, temperature=0.5)
        )

        loaded = storage.load_recommendation_slate("recommendation-1")

        assert loaded.temperature == 0.5

    def test_preserves_item_order(
        self,
        storage,
        recommendation_slate,
    ):
        storage.save_recommendation_slate(recommendation_slate)

        loaded = storage.load_recommendation_slate("recommendation-1")

        assert tuple(item.product_id for item in loaded.items) == (
            "product-1",
            "product-2",
        )

    def test_preserves_policy_decisions(
        self,
        storage,
        recommendation_slate,
    ):
        storage.save_recommendation_slate(recommendation_slate)

        loaded = storage.load_recommendation_slate("recommendation-1")

        assert loaded.decisions == recommendation_slate.decisions

    def test_round_trips_decision_time_snapshot(
        self,
        storage,
        recommendation_slate,
        timestamp,
    ):
        snapshot = UserPreferenceState(
            user_id="user-1",
            preference=(0.1, -0.2, 0.3),
            interaction_count=4,
            updated_at=timestamp,
        )
        slate = replace(
            recommendation_slate,
            decision_state=snapshot,
            candidate_product_ids=("product-1", "product-2", "product-3"),
        )

        storage.save_recommendation_slate(slate)

        loaded = storage.load_recommendation_slate("recommendation-1")

        assert loaded == slate
        assert loaded.decision_state == snapshot
        assert loaded.candidate_product_ids == (
            "product-1",
            "product-2",
            "product-3",
        )

    def test_loads_legacy_slate_without_decision_snapshot(
        self,
        storage,
        timestamp,
    ):
        legacy_data = {
            "recommendation_id": "legacy-1",
            "user_id": "user-1",
            "items": [{"product_id": "product-1", "position": 0}],
            "policy_name": "linucb",
            "policy_version": "1.0",
            "decisions": [],
            "created_at": timestamp.isoformat(),
        }
        path = storage.record_path(RECOMMENDATIONS_RECORD_TYPE, "legacy-1")
        storage.write_record(path, "recommendation_slate", legacy_data)

        loaded = storage.load_recommendation_slate("legacy-1")

        assert loaded.decision_state is None
        assert loaded.candidate_product_ids == ()

    def test_missing_recommendation_returns_none(self, storage):
        assert storage.load_recommendation_slate("missing-recommendation") is None

    def test_rejects_wrong_slate_type(self, storage):
        with pytest.raises(TypeError):
            storage.save_recommendation_slate({})


class TestInteractionStorage:
    def test_save_and_load_interaction(
        self,
        storage,
        interaction,
    ):
        storage.save_interaction(interaction)

        loaded = storage.load_interaction("recommendation-1")

        assert loaded == interaction

    def test_preserves_display_order(
        self,
        storage,
        interaction,
    ):
        storage.save_interaction(interaction)

        loaded = storage.load_interaction("recommendation-1")

        assert loaded.displayed_product_ids == (
            "product-1",
            "product-2",
        )

    def test_missing_interaction_returns_none(self, storage):
        assert storage.load_interaction("missing-recommendation") is None

    def test_rejects_wrong_interaction_type(self, storage):
        with pytest.raises(TypeError):
            storage.save_interaction({})

    def test_list_interactions(self, storage, interaction, timestamp):
        second_interaction = Interaction(
            recommendation_id="recommendation-2",
            user_id="user-1",
            displayed_product_ids=("product-3",),
            policy_name="linucb",
            policy_version="1.0",
            displayed_at=timestamp,
        )

        storage.save_interaction(interaction)
        storage.save_interaction(second_interaction)

        loaded = storage.list_interactions()

        assert len(loaded) == 2
        assert {item.recommendation_id for item in loaded} == {
            "recommendation-1",
            "recommendation-2",
        }

    def test_list_interactions_filters_by_user(
        self,
        storage,
        interaction,
        timestamp,
    ):
        second_interaction = Interaction(
            recommendation_id="recommendation-2",
            user_id="user-2",
            displayed_product_ids=("product-3",),
            policy_name="linucb",
            policy_version="1.0",
            displayed_at=timestamp,
        )

        storage.save_interaction(interaction)
        storage.save_interaction(second_interaction)

        loaded = storage.list_interactions(user_id="user-1")

        assert len(loaded) == 1
        assert loaded[0].user_id == "user-1"

    def test_list_interactions_returns_empty_tuple(self, storage):
        assert storage.list_interactions() == ()


class TestFeedbackStorage:
    def test_save_and_load_feedback(
        self,
        storage,
        ranking_feedback,
    ):
        storage.save_feedback(ranking_feedback)

        loaded = storage.load_feedback("recommendation-1")

        assert loaded == ranking_feedback

    def test_preserves_ranking_order(
        self,
        storage,
        ranking_feedback,
    ):
        storage.save_feedback(ranking_feedback)

        loaded = storage.load_feedback("recommendation-1")

        assert loaded.ranked_product_ids == (
            "product-2",
            "product-1",
        )

    def test_feedback_claim_rejects_concurrent_claim(
        self,
        storage,
    ):
        with (
            storage.feedback_claim(
                "user-1",
                "recommendation-1",
                policy_name="linucb",
                policy_version="1.0",
            ),
            pytest.raises(
                ValueError,
                match="already being processed",
            ),
            storage.feedback_claim(
                "user-1",
                "recommendation-1",
                policy_name="linucb",
                policy_version="1.0",
            ),
        ):
            pass

    def test_feedback_claim_releases_lock_after_exception(
        self,
        storage,
    ):
        with (
            pytest.raises(RuntimeError, match="Simulated failure"),
            storage.feedback_claim(
                "user-1",
                "recommendation-1",
                policy_name="linucb",
                policy_version="1.0",
            ),
        ):
            raise RuntimeError("Simulated failure")

        with storage.feedback_claim(
            "user-1",
            "recommendation-1",
            policy_name="linucb",
            policy_version="1.0",
        ):
            pass

    def test_feedback_claims_are_isolated_across_different_policies(
        self,
        storage,
    ):
        with (
            storage.feedback_claim(
                "user-1",
                "recommendation-1",
                policy_name="linucb",
                policy_version="1.0",
            ),
            storage.feedback_claim(
                "user-2",
                "recommendation-2",
                policy_name="linucb",
                policy_version="2.0",
            ),
        ):
            pass

    def test_feedback_update_saves_all_records(
        self,
        storage,
        ranking_feedback,
        preference_state,
    ):
        policy_state = {
            "schema_version": 1,
            "users": {},
        }

        storage.save_feedback_update(
            feedback=ranking_feedback,
            preference_state=preference_state,
            policy_name="linucb",
            policy_version="1.0",
            policy_state=policy_state,
        )

        assert storage.load_feedback("recommendation-1") == ranking_feedback
        assert storage.load_preference_state("user-1") == preference_state
        assert storage.load_policy_state("linucb", "1.0") == policy_state

    def test_feedback_claim_rejects_concurrent_updates_to_same_policy(
        self,
        storage,
    ):
        with (
            storage.feedback_claim(
                "user-1",
                "recommendation-1",
                policy_name="linucb",
                policy_version="1.0",
            ),
            pytest.raises(
                ValueError,
                match="already being processed",
            ),
            storage.feedback_claim(
                "user-2",
                "recommendation-2",
                policy_name="linucb",
                policy_version="1.0",
            ),
        ):
            pass

    def test_feedback_claim_allows_different_policy_names(
        self,
        storage,
    ):
        with (
            storage.feedback_claim(
                "user-1",
                "recommendation-1",
                policy_name="linucb",
                policy_version="1.0",
            ),
            storage.feedback_claim(
                "user-2",
                "recommendation-2",
                policy_name="random",
                policy_version="1.0",
            ),
        ):
            pass

    def test_feedback_update_rolls_back_when_feedback_save_fails(
        self,
        storage,
        ranking_feedback,
        preference_state,
        monkeypatch,
    ):
        previous_preference = preference_state

        storage.save_preference_state(previous_preference)

        previous_policy = {
            "schema_version": 1,
            "users": {"user-1": {"update_count": 1}},
        }

        storage.save_policy_state(
            "linucb",
            "1.0",
            previous_policy,
        )

        def failing_save_feedback(feedback):
            raise OSError("Simulated feedback write failure.")

        monkeypatch.setattr(
            storage,
            "save_feedback",
            failing_save_feedback,
        )

        updated_preference = UserPreferenceState(
            user_id="user-1",
            preference=(0.8, 0.6, 0.4),
            interaction_count=6,
            updated_at=preference_state.updated_at,
        )

        with pytest.raises(OSError, match="Simulated feedback write failure"):
            storage.save_feedback_update(
                feedback=ranking_feedback,
                preference_state=updated_preference,
                policy_name="linucb",
                policy_version="1.0",
                policy_state={"schema_version": 1, "users": {}},
            )

        assert storage.load_preference_state("user-1") == previous_preference
        assert storage.load_policy_state("linucb", "1.0") == previous_policy
        assert storage.load_feedback("recommendation-1") is None

    def test_preserves_submission_timestamp(
        self,
        storage,
        ranking_feedback,
    ):
        storage.save_feedback(ranking_feedback)

        loaded = storage.load_feedback("recommendation-1")

        assert loaded.submitted_at == ranking_feedback.submitted_at

    def test_missing_feedback_returns_none(self, storage):
        assert storage.load_feedback("missing-recommendation") is None

    def test_rejects_wrong_feedback_type(self, storage):
        with pytest.raises(TypeError):
            storage.save_feedback({})


class TestPolicyStorage:
    def test_save_and_load_policy_state(self, storage):
        policy_state = {
            "schema_version": 1,
            "users": {
                "user-1": {
                    "a_matrix": [[1.0, 0.0], [0.0, 1.0]],
                    "b_vector": [0.5, 0.8],
                    "update_count": 2,
                }
            },
        }

        storage.save_policy_state(
            policy_name="linucb",
            policy_version="1.0",
            state=policy_state,
        )

        loaded = storage.load_policy_state(
            policy_name="linucb",
            policy_version="1.0",
        )

        assert loaded == policy_state

    def test_policy_state_supports_numpy_arrays(self, storage):
        policy_state = {
            "matrix": np.array([[1.0, 0.0], [0.0, 1.0]]),
            "vector": np.array([0.5, 0.8]),
        }

        storage.save_policy_state(
            "linucb",
            "1.0",
            policy_state,
        )

        loaded = storage.load_policy_state("linucb", "1.0")

        assert loaded["matrix"] == [
            [1.0, 0.0],
            [0.0, 1.0],
        ]
        assert loaded["vector"] == [0.5, 0.8]

    def test_missing_policy_state_returns_none(self, storage):
        assert storage.load_policy_state("linucb", "1.0") is None

    def test_policy_versions_are_isolated(self, storage):
        storage.save_policy_state(
            "linucb",
            "1.0",
            {"value": 1},
        )

        storage.save_policy_state(
            "linucb",
            "2.0",
            {"value": 2},
        )

        assert storage.load_policy_state(
            "linucb",
            "1.0",
        ) == {"value": 1}

        assert storage.load_policy_state(
            "linucb",
            "2.0",
        ) == {"value": 2}

    def test_rejects_non_mapping_policy_state(self, storage):
        with pytest.raises(TypeError):
            storage.save_policy_state("linucb", "1.0", [])

    def test_rejects_empty_policy_name(self, storage):
        with pytest.raises(ValueError):
            storage.save_policy_state("", "1.0", {})

    def test_rejects_empty_policy_version(self, storage):
        with pytest.raises(ValueError):
            storage.save_policy_state("linucb", "", {})


class TestRecordValidation:
    def test_rejects_unsupported_schema_version(self, storage):
        path = storage.record_path("preferences", "user-1")
        path.parent.mkdir(parents=True)

        path.write_text(
            '{"schema_version": 999, "record_type": "preference_state", "data": {}}',
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="schema version"):
            storage.load_preference_state("user-1")

    def test_rejects_wrong_record_type(self, storage):
        path = storage.record_path("preferences", "user-1")
        path.parent.mkdir(parents=True)

        path.write_text(
            '{"schema_version": 1, "record_type": "interaction", "data": {}}',
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="record type"):
            storage.load_preference_state("user-1")

    def test_rejects_corrupted_json(self, storage):
        path = storage.record_path("preferences", "user-1")
        path.parent.mkdir(parents=True)
        path.write_text("{invalid-json", encoding="utf-8")

        with pytest.raises(ValueError, match="invalid JSON"):
            storage.load_preference_state("user-1")

    def test_rejects_naive_timestamps(self, storage):
        with pytest.raises(ValueError, match="timezone-aware"):
            storage.parse_timestamp("2026-11-25T12:00:00")

    def test_accepts_timezone_aware_timestamps(self, storage):
        timestamp = storage.parse_timestamp("2026-11-25T12:00:00+00:00")

        assert timestamp.utcoffset().total_seconds() == 0

    def test_rejects_non_finite_json_values(self, storage):
        path = storage.record_path("policies", "linucb:1.0")

        with pytest.raises(ValueError, match="finite"):
            storage.write_record(
                path,
                "policy_state",
                {"value": float("nan")},
            )

    def test_rejects_unsupported_json_values(self, storage):
        with pytest.raises(TypeError, match="Unsupported JSON value"):
            storage.normalize_json_value(object())

    def test_rejects_non_string_mapping_keys(self, storage):
        with pytest.raises(TypeError, match="keys must be strings"):
            storage.normalize_json_value({1: "value"})

    def test_feedback_claim_rejects_concurrent_claim_for_same_user(
        self,
        storage,
    ):
        with (
            storage.feedback_claim(
                "user-1",
                "recommendation-1",
                policy_name="linucb",
                policy_version="1.0",
            ),
            pytest.raises(
                ValueError,
                match="already being processed",
            ),
            storage.feedback_claim(
                "user-1",
                "recommendation-2",
                policy_name="linucb",
                policy_version="1.0",
            ),
        ):
            pass

    def test_feedback_claim_rejects_same_recommendation_for_different_users(
        self,
        storage,
    ):
        with (
            storage.feedback_claim(
                "user-1",
                "recommendation-1",
                policy_name="linucb",
                policy_version="1.0",
            ),
            pytest.raises(
                ValueError,
                match="already being processed",
            ),
            storage.feedback_claim(
                "user-2",
                "recommendation-1",
                policy_name="linucb",
                policy_version="1.0",
            ),
        ):
            pass


class TestPendingInteractions:
    """Pending interactions are those shown to a user but not yet ranked."""

    @staticmethod
    def _interaction(recommendation_id, user_id, timestamp):
        return Interaction(
            recommendation_id=recommendation_id,
            user_id=user_id,
            displayed_product_ids=("product-1",),
            policy_name="linucb",
            policy_version="1.0",
            displayed_at=timestamp,
        )

    def test_lists_only_interactions_without_feedback(
        self,
        storage,
        interaction,
        timestamp,
        ranking_feedback,
    ):
        pending = self._interaction("recommendation-2", "user-1", timestamp)
        storage.save_interaction(interaction)
        storage.save_interaction(pending)
        storage.save_feedback(ranking_feedback)

        loaded = storage.list_pending_interactions()

        assert [item.recommendation_id for item in loaded] == ["recommendation-2"]

    def test_filters_pending_interactions_by_user(self, storage, timestamp):
        storage.save_interaction(
            self._interaction("recommendation-1", "user-1", timestamp)
        )
        storage.save_interaction(
            self._interaction("recommendation-2", "user-2", timestamp)
        )

        loaded = storage.list_pending_interactions(user_id="user-2")

        assert [item.user_id for item in loaded] == ["user-2"]

    def test_returns_empty_tuple_when_nothing_is_pending(self, storage):
        assert storage.list_pending_interactions() == ()
