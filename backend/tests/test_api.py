import io
import json

import pandas as pd
import pytest

from app.config import get_settings
from app.services import storage

from .conftest import wait


def up(client, name, raw):
    return client.post("/api/datasets", files={"file": (name, raw)})


def test_every_format_gives_the_same_table(client):
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "x"]})
    x = io.BytesIO()
    df.to_excel(x, index=False)
    files = {
        "t.csv": df.to_csv(index=False).encode(),
        "t.json": df.to_json(orient="records").encode(),
        "t2.json": df.to_json(orient="records", lines=True).encode(),
        "t.xlsx": x.getvalue(),
        "t.tsv": df.to_csv(index=False, sep="\t").encode(),
    }
    for name, raw in files.items():
        r = up(client, name, raw)
        assert r.status_code == 201, (name, r.text)
        assert r.json()["rows"] == 3
        rows = client.post(f"/api/datasets/{r.json()['id']}/rows", json={}).json()["rows"]
        assert [x["v"] for x in rows] == [[1, "x"], [2, "y"], [3, "x"]]


@pytest.mark.parametrize(
    "name, raw, status",
    [
        ("run.exe", b"MZ", 422),
        ("a.csv", b"", 422),
        ("a.csv", b"\x00\x01\x02", 422),
        ("a.xlsx", b"not a zip", 422),
        ("a.json", b"{bad", 422),
        ("a.csv", b"only_header\n", 422),
    ],
)
def test_bad_uploads_are_rejected_cleanly(client, name, raw, status):
    r = up(client, name, raw)
    assert r.status_code == status and "Traceback" not in r.text and r.json()["error"]["message"]


def test_upload_size_limit(client, monkeypatch):
    monkeypatch.setattr(get_settings(), "max_upload_mb", 0)
    assert up(client, "a.csv", b"a,b\n1,2\n3,4\n").status_code == 413


def test_filters_sort_and_paging(client, demo_id):
    q = {
        "filters": [
            {"column": "plan", "op": "eq", "value": "Premium"},
            {"column": "tenure_months", "op": "gte", "value": 24},
        ],
        "sort": "tenure_months",
        "descending": True,
        "page_size": 10,
    }
    r = client.post(f"/api/datasets/{demo_id}/rows", json=q).json()
    t = r["columns"].index("tenure_months")
    vals = [x["v"][t] for x in r["rows"]]
    assert vals == sorted(vals, reverse=True) and min(vals) >= 24 and 10 <= r["matched"] < r["total"]
    assert (
        client.post(
            f"/api/datasets/{demo_id}/rows", json={"filters": [{"column": "nope", "op": "eq", "value": 1}]}
        ).status_code
        == 422
    )


def test_cleaning_is_versioned_and_reversible(client, demo_id):
    before = client.get(f"/api/datasets/{demo_id}").json()
    ops = [r["operation"] for r in before["profile"]["recommendations"] if r["severity"] == "high"]
    after = client.post(f"/api/datasets/{demo_id}/operations", json={"operations": ops}).json()
    assert (
        after["profile"]["duplicates"] == 0 and after["quality"] > before["quality"] and after["version"] == 3
    )
    back = client.post(f"/api/datasets/{demo_id}/version", json={"version": 1}).json()
    assert back["rows"] == before["rows"] == 2438
    again = client.post(
        f"/api/datasets/{demo_id}/operations",
        json={"operations": [{"op": "drop_column", "column": "region"}]},
    ).json()
    assert [v["number"] for v in again["versions"]] == [1, 2]


def test_failed_batch_changes_nothing(client, demo_id):
    ops = [{"op": "drop_duplicates"}, {"op": "drop_column", "column": "nope"}]
    assert client.post(f"/api/datasets/{demo_id}/operations", json={"operations": ops}).status_code == 422
    assert client.get(f"/api/datasets/{demo_id}").json()["version"] == 1


def test_export_neutralises_formulas(client):
    d = up(client, "x.csv", b"name,v\n=cmd(),1\nok,2\n").json()
    r = client.get(f"/api/datasets/{d['id']}/export")
    assert "'=cmd()" in r.text and r.headers["content-type"].startswith("text/csv")


def test_full_experiment_lifecycle(client, other, demo_id):
    s = client.get(f"/api/datasets/{demo_id}/feature-suggestions", params={"target": "churned"}).json()
    feats = [i["feature"] for i in s["items"] if i["suggested"]]
    body = {
        "dataset_id": demo_id,
        "task": "classification",
        "target": "churned",
        "features": feats,
        "cv_folds": 3,
        "models": [{"key": "logistic"}, {"key": "tree", "params": {"max_depth": 4}}],
    }
    r = client.post("/api/experiments", json=body)
    assert r.status_code == 202, r.text
    eid = r.json()["id"]
    assert wait(client, eid)["status"] == "done"
    e = client.get(f"/api/experiments/{eid}").json()
    assert e["score"] > 0.7 and e["config"]["models"][1]["params"]["max_depth"] == 4 and len(e["runs"]) == 3
    run = next(x for x in e["runs"] if x["model"] == "logistic")
    form = client.get(f"/api/runs/{run['id']}/form").json()
    p = client.post(
        f"/api/runs/{run['id']}/predict", json={"rows": [{f["name"]: f["default"] for f in form["fields"]}]}
    ).json()["predictions"][0]
    assert 0 <= p["probabilities"][1]["p"] <= 1 and not p["notes"]

    # the analyst explains the real result
    a = client.post(
        f"/api/datasets/{demo_id}/analyst", json={"question": "Explain these results in simple terms."}
    ).json()[1]
    assert "ROC" in a["content"] or "ranks them correctly" in a["content"]
    assert a["meta"]["evidence"][0]["result"]["experiments"][0]["test"]["roc_auc"] == pytest.approx(
        e["score"]
    )

    # other workspaces can't see any of it
    for path in (
        f"datasets/{demo_id}",
        f"experiments/{eid}",
        f"runs/{run['id']}/form",
        f"datasets/{demo_id}/analyst",
        f"datasets/{demo_id}/export",
    ):
        assert other.get(f"/api/{path}").status_code == 404
    assert other.get("/api/experiments").json() == []
    assert other.post("/api/experiments", json=body).status_code == 404

    # a tampered model file is refused
    path = storage._path("models", f"{run['id']}.joblib")
    path.write_bytes(path.read_bytes() + b"x")
    assert client.post(f"/api/runs/{run['id']}/predict", json={"rows": [{}]}).status_code == 409

    assert client.patch(f"/api/experiments/{eid}", json={"notes": "good"}).json()["notes"] == "good"
    assert client.delete(f"/api/datasets/{demo_id}").status_code == 204
    assert client.get(f"/api/experiments/{eid}").status_code == 404 and not path.exists()


@pytest.mark.parametrize(
    "extra",
    [
        {"task": "clustering", "features": ["tenure_months", "weekly_hours", "contract"]},
        {"task": "anomaly", "features": ["tenure_months", "monthly_fee"]},
    ],
)
def test_unsupervised_tasks(client, demo_id, extra):
    eid = client.post("/api/experiments", json={"dataset_id": demo_id, **extra}).json()["id"]
    assert wait(client, eid)["status"] == "done"
    assert client.get(f"/api/experiments/{eid}").json()["runs"][0]["artifacts"]


def test_forecast_task(client):
    d = client.post("/api/datasets/demo", json={"key": "bikes"}).json()["id"]
    eid = client.post(
        "/api/experiments",
        json={"dataset_id": d, "task": "forecast", "date": "date", "value": "rentals", "horizon": 14},
    ).json()["id"]
    assert wait(client, eid)["status"] == "done"
    assert len(client.get(f"/api/experiments/{eid}").json()["runs"]) == 3


def test_config_errors_surface_before_training(client, demo_id):
    r = client.post(
        "/api/experiments",
        json={
            "dataset_id": demo_id,
            "task": "classification",
            "target": "churned",
            "features": ["customer_id"],
            "models": [{"key": "tree"}],
        },
    )
    assert r.status_code == 422 and "customer_id" in r.json()["error"]["message"]


def test_requires_session_and_validates(client, _app):
    client.cookies.clear()
    assert client.get("/api/overview").status_code == 401


def test_overview_and_settings(client, demo_id):
    assert (
        client.put("/api/settings", json={"display_name": "Ada", "default_cv_folds": 4}).json()["settings"][
            "default_cv_folds"
        ]
        == 4
    )
    assert client.put("/api/settings", json={"default_cv_folds": 99}).status_code == 422
    o = client.get("/api/overview").json()
    assert o["totals"]["datasets"] == 1 and o["totals"]["rows"] == 2438
    json.dumps(client.get("/api/showcase").json(), allow_nan=False)
