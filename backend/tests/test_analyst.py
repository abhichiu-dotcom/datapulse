import json

import httpx
import pytest
from pydantic import SecretStr

from app.config import Settings
from app.services import demo, profiling
from app.services.analyst import builtin, llm
from app.services.analyst.tools import Context


@pytest.fixture(scope="module")
def ctx():
    df = demo.load("retention")
    return Context("Subscribers", df, profiling.profile(df), [])


QUESTIONS = [
    ("What are the most important patterns in this dataset?", "top_relationships"),
    ("Which variables are most strongly correlated?", "strongest_correlations"),
    ("Are there any unusual observations?", "unusual_rows"),
    ("What factors appear to influence the target variable?", "target_drivers"),
    ("Which machine learning model should I try?", "recommend_models"),
    ("Explain these results in simple terms.", "model_results"),
    ("What additional analysis should I perform?", "dataset_overview"),
    ("Compare churned by contract", "compare_groups"),
    ("Tell me about weekly hours", "column_details"),
]


@pytest.mark.parametrize("q, tool", QUESTIONS)
def test_builtin_routes_and_every_number_is_grounded(ctx, q, tool):
    a = builtin.answer(q, ctx)
    assert a["evidence"][0]["tool"] == tool
    assert llm.unsupported_numbers(a["content"], a["evidence"], ctx, []) == []


def test_builtin_admits_when_it_cannot_help(ctx):
    a = builtin.answer("why is the sky blue", ctx)
    assert "couldn't match" in a["content"] and not a["evidence"]


def test_compare_matches_pandas(ctx):
    a = builtin.answer("churned by contract", ctx)
    want = ctx.df.groupby("contract")["churned"].mean()["Monthly"] * 100
    got = next(g for g in a["evidence"][0]["result"]["groups"] if g["group"] == "Monthly")["mean"]
    assert got == pytest.approx(float(want))


def _settings(provider):
    return Settings(llm_provider=provider, llm_api_key=SecretStr("sk-test"), llm_model="m", _env_file=None)


def test_anthropic_tool_loop_and_number_check(ctx):
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        seen.append(body)
        assert req.headers["x-api-key"] == "sk-test"
        if len(seen) == 1:
            return httpx.Response(
                200,
                json={
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "t1",
                            "name": "compare_groups",
                            "input": {"value": "churned", "by": "contract"},
                        }
                    ]
                },
            )
        assert body["messages"][-1]["content"][0]["tool_use_id"] == "t1"
        return httpx.Response(
            200,
            json={
                "content": [
                    {
                        "type": "text",
                        "text": "Monthly subscribers cancel 28.6% of the time, costing $48,213 a year.",
                    }
                ]
            },
        )

    r = llm.answer(
        _settings("anthropic"),
        [{"role": "user", "content": "who cancels?"}],
        ctx,
        httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert r["evidence"][0]["tool"] == "compare_groups" and r["unsupported"] == ["48,213"]


def test_openai_compatible_tool_loop(ctx):
    n = []

    def handler(req: httpx.Request) -> httpx.Response:
        n.append(1)
        msg = (
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "c",
                        "type": "function",
                        "function": {"name": "dataset_overview", "arguments": "{}"},
                    }
                ],
            }
            if len(n) == 1
            else {"role": "assistant", "content": "There are 2,438 rows."}
        )
        return httpx.Response(200, json={"choices": [{"message": msg}]})

    r = llm.answer(
        _settings("openai"),
        [{"role": "user", "content": "size?"}],
        ctx,
        httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert r["content"] == "There are 2,438 rows." and r["unsupported"] == []


def test_llm_failure_falls_back(client, demo_id, monkeypatch):
    from app.api import analyst

    monkeypatch.setattr(analyst, "get_settings", lambda: _settings("anthropic"))
    real = httpx.Client
    monkeypatch.setattr(
        llm.httpx, "Client", lambda **k: real(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    )
    m = client.post(
        f"/api/datasets/{demo_id}/analyst", json={"question": "Which variables are correlated?"}
    ).json()[1]["meta"]
    assert m["engine"] == "builtin" and m["fallback"]
