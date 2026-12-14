"""Simulator-over-HTTP: a SyntheticUser ranks slates through the API.

Seeded smoke check on 4 users and a 12-item catalog. It shows the wiring works;
it is not evidence of learning. The benchmark (docs/benchmark-protocol.md) is.
"""

import numpy as np
from fastapi.testclient import TestClient

from app.api.recommender_routes import get_service
from app.recommender_main import create_app
from app.recommender_settings import RecommenderSettings
from app.services.recommender_service import RecommenderService
from closet_canvas.rl_recommender.config import PolicyConfig, SlateConfig
from closet_canvas.sim.harness import build_recommender_from_configs
from closet_canvas.sim.personas import PROFILES, SyntheticUser

ROUNDS = 8
USERS = 4


def _service(service: RecommenderService, tmp_path, policy: str, seed: int = 0):
    recommender = build_recommender_from_configs(
        service.catalog,
        tmp_path / policy,
        policy_config=PolicyConfig(name=policy),
        slate_config=SlateConfig(
            size=5, candidate_pool_size=len(service.catalog.product_ids)
        ),
        seed=seed,
    )
    return RecommenderService(
        catalog=service.catalog,
        recommender=recommender,
        image_dir=tmp_path / "none",
        seed=seed,
    )


def _drive(service: RecommenderService, user_index: int) -> list[float]:
    """Run one synthetic user through the HTTP API; return utility per round."""
    catalog = service.catalog
    app = create_app(RecommenderSettings(storage_dir="/unused", image_dir="/unused"))
    app.dependency_overrides[get_service] = lambda: service
    client = TestClient(app)

    user_id = client.post("/api/v1/users").json()["user_id"]
    anchor = catalog.embeddings[[user_index % len(catalog.product_ids)]]
    user = SyntheticUser(
        user_id=user_id,
        anchors=anchor,
        profile=PROFILES["stable"],
        seed=100 + user_index,
    )

    utilities = []
    for _ in range(ROUNDS):
        slate = client.post(f"/api/v1/users/{user_id}/slates").json()
        items = [item["product_id"] for item in slate["items"]]
        embeddings = catalog.get_embeddings(items)
        utilities.append(float(user.utilities(embeddings).mean()))
        ranking = user.rank(items, embeddings=embeddings)
        response = client.post(
            f"/api/v1/slates/{slate['recommendation_id']}/ranking",
            json={"user_id": user_id, "ranked_product_ids": list(ranking)},
        )
        assert response.status_code == 200, response.text
        user.step()

    return utilities


def test_learned_policy_beats_random_over_http(service, tmp_path) -> None:
    learned = _service(service, tmp_path, "linucb")
    random_policy = _service(service, tmp_path, "random")

    learned_late = []
    random_late = []
    for index in range(USERS):
        learned_late.append(np.mean(_drive(learned, index)[ROUNDS // 2 :]))
        random_late.append(np.mean(_drive(random_policy, index)[ROUNDS // 2 :]))

    # Late-round utility of the learned policy must exceed Random on average.
    assert np.mean(learned_late) > np.mean(random_late)
