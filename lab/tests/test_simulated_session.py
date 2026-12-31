"""Simulated user over HTTP: a SyntheticUser ranks slates through the session API.

Checks the wiring: slates, rankings, settling and Stop. It is not evidence of
learning; the benchmark (docs/evaluation.md) is.
"""

from closet_lab.evaluation.domain.personas import PROFILES, SyntheticUser

ROUNDS = 6


def test_simulated_user_completes_a_session_over_http(client) -> None:
    catalog = client.app.state.recommender_service.catalog
    user = SyntheticUser(
        user_id="sim-http-1",
        anchors=catalog.embeddings[[0]],
        profile=PROFILES["stable"],
        seed=5,
    )
    session_id = client.post("/api/v1/sessions").json()["session_id"]

    states = []
    for _ in range(ROUNDS):
        slate = client.post(f"/api/v1/sessions/{session_id}/slates").json()
        shown = tuple(item["product_id"] for item in slate["items"])
        embeddings = catalog.get_embeddings(shown)
        ranked = user.rank(
            shown,
            embeddings=embeddings,
            bias=user.bias_for(catalog, shown),
        )
        response = client.post(
            f"/api/v1/sessions/{session_id}/slates/{slate['recommendation_id']}/ranking",
            json={"ranked_product_ids": list(ranked)},
        )
        assert response.status_code == 200, response.text
        states.append(response.json()["state"])
        user.step()

    assert states[-1] in {"active", "settled"}
    picks = client.get(f"/api/v1/sessions/{session_id}/picks").json()["items"]
    assert len(picks) == 5

    assert (
        client.post(f"/api/v1/sessions/{session_id}/stop", json={}).status_code == 200
    )
    assert client.get(f"/api/v1/sessions/{session_id}").json()["state"] == "stopped"
