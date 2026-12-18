"""Step 16: PTU vs pay-as-you-go and full RAG cost. Offline tests on the synthetic store."""

import pytest

from finops import tools as t

T = "2026-12-18"
SUPPORT = {"input_tokens_month": 32e6, "output_tokens_month": 8e6, "model": "gpt-6.2-sol", "today": T}


# 40M tokens a month: the smallest PTU deployment costs far more than pay-as-you-go
def test_small_workload_stays_on_paygo():
    d = t.ptu_vs_paygo(**SUPPORT)["data"]
    assert d["paygo_monthly"] == 144.0  # 32M x $2 + 8M x $10
    assert d["ptus"] == 15 and d["ptu_hourly_monthly"] == 10950.0  # 15 x 730 h x $1
    assert d["ptu_reserved_1y_monthly"] == pytest.approx(3285.0)
    assert d["ptu_reserved_1m_monthly"] == 3900.0  # 15 x $260
    assert d["cheapest_ptu_monthly"] == pytest.approx(3285.0) and d["ptu_minus_paygo_monthly"] == pytest.approx(3141.0)
    assert d["verdict"] == "pay-as-you-go is cheaper" and d["ptu_to_paygo_ratio"] == 22.8
    assert "list prices" in d["price_basis"]


# A large enough workload flips the verdict
def test_large_workload_can_favour_ptu():
    d = t.ptu_vs_paygo(**{**SUPPORT, "input_tokens_month": 2e9, "output_tokens_month": 4e8})["data"]
    assert d["paygo_monthly"] > d["cheapest_ptu_monthly"] and d["verdict"].startswith("PTU may be cheaper")
    assert "75%" in d["verdict"]


# Unverified prices are named and make the result partial; old prices make it stale
def test_unverified_and_stale_prices_are_flagged():
    r = t.ptu_vs_paygo(**SUPPORT)
    assert r["status"] == "partial" and "aoai_ptu/global/hourly" in r["note"]
    assert all(p["verified"] is False for p in r["data"]["prices_used"])
    assert {p["region"] for p in r["data"]["prices_used"]} == {"global"}
    assert t.ptu_vs_paygo(**{**SUPPORT, "today": "2027-02-01"})["status"] == "stale"


# A price the user supplies is used and labelled as theirs
def test_overrides_are_used_and_labelled():
    d = t.ptu_vs_paygo(**SUPPORT, overrides={"aoai_ptu/global/hourly": 0.5})["data"]
    assert d["ptu_hourly_monthly"] == 5475.0
    assert any(p["source"] == "supplied with the question" for p in d["prices_used"])
    assert t.ptu_vs_paygo(**SUPPORT, overrides={"x": -1})["status"] == "error"


# An existing application uses its own token mix; Batch saving uses the batch discount
def test_existing_application_and_batch():
    d = t.ptu_vs_paygo(application="triage-assistant", async_share=0.3, today=T)["data"]
    assert d["paygo_monthly"] == 621.74 and d["batch_saving_monthly"] == pytest.approx(621.74 * 0.3 * 0.5, abs=0.01)
    assert t.ptu_vs_paygo(application="search-assist", today=T)["status"] == "error"  # already provisioned


def test_ptu_input_validation():
    assert t.ptu_vs_paygo(**SUPPORT, deployment="moon")["status"] == "error"
    assert t.ptu_vs_paygo(**SUPPORT, ptus=12)["status"] == "error"  # below the minimum
    assert t.ptu_vs_paygo(**SUPPORT, ptus=17)["status"] == "error"  # not a step of 5
    assert t.ptu_vs_paygo(**SUPPORT, deployment="regional")["status"] == "error"  # needs ptus
    assert t.ptu_vs_paygo(model="gpt-6.1-terra", today=T)["status"] == "error"


RAG = {"input_tokens_month": 32e6, "output_tokens_month": 8e6, "model": "gpt-6.1-terra", "today": T}


# Missing prices are listed and left out of the total, never filled in
def test_rag_missing_prices_left_out():
    r = t.rag_cost(**RAG, embedding_tokens_month=5e6, search_cu_hours_month=200, search_storage_gb=2, redis_nodes=2)
    d = r["data"]
    lines = {x["component"]: x["monthly_cost"] for x in d["lines"]}
    assert lines["model tokens"] == 72.0 and lines["AI Search (serverless)"] == pytest.approx(
        200 * 0.2712 + 2 * 0.246, abs=0.01
    )
    assert lines["embeddings"] is None and lines["semantic cache (Redis)"] is None
    assert not d["total_complete"] and d["total_monthly"] == pytest.approx(72.0 + 54.73, abs=0.01)
    assert r["status"] == "partial" and "redis/managed/node" in r["note"]


# The semantic cache check compares model saving with hosting cost
def test_semantic_cache_pays_for_itself_check():
    over = {"redis/managed/node": 0.2}
    d = t.rag_cost(**RAG, semantic_cache_hit_rate=0.3, redis_nodes=2, search_sku="none", overrides=over)["data"]
    c = d["semantic_cache"]
    assert c["model_saving_monthly"] == pytest.approx(21.6) and c["hosting_monthly"] == 292.0
    assert c["pays_for_itself"] is False and d["largest_component"] == "semantic cache (Redis)"
    big = t.rag_cost(**{**RAG, "input_tokens_month": 3e9, "output_tokens_month": 6e8}, semantic_cache_hit_rate=0.3,
                     redis_nodes=2, search_sku="none", overrides=over)["data"]  # fmt: skip
    assert big["semantic_cache"]["pays_for_itself"] is True


# Dedicated search is a fixed monthly cost per search unit; serverless needs measured CU-hours
def test_rag_search_tiers_and_missing_inputs():
    d = t.rag_cost(**RAG, search_sku="s1", search_replicas=2, conversations_month=10_000)["data"]
    assert {x["component"]: x["monthly_cost"] for x in d["lines"]}["AI Search (s1)"] == pytest.approx(490.56)
    assert d["cost_per_conversation"] == pytest.approx((72.0 + 490.56) / 10_000, abs=1e-4)
    d = t.rag_cost(**RAG)["data"]
    assert d["missing_inputs"] and not d["total_complete"]


def test_rag_input_validation():
    assert t.rag_cost(**RAG, search_sku="huge")["status"] == "error"
    assert t.rag_cost(**RAG, semantic_cache_hit_rate=1.0)["status"] == "error"
    assert t.rag_cost(**{**RAG, "model": "nope"})["status"] == "error"
    assert t.rag_cost(**RAG, redis_nodes=-1)["status"] == "error"


# Dedicated search is billed per replica x partition, with the SLA that replica count gives
def test_dedicated_search_replicas_and_sla():
    def detail(replicas):
        lines = t.rag_cost(**RAG, search_sku="s1", search_replicas=replicas)["data"]["lines"]
        return next(x for x in lines if x["component"] == "AI Search (s1)")

    assert "no SLA" in detail(1)["detail"] and "read SLA only" in detail(2)["detail"]
    three = detail(3)
    assert "read-write SLA" in three["detail"] and three["monthly_cost"] == pytest.approx(3 * 245.28)
    assert t.rag_cost(**RAG, search_sku="s1", search_partitions=0)["status"] == "error"


# The Batch discount is the one price confirmed in Microsoft's docs
def test_batch_price_is_verified():
    d = t.ptu_vs_paygo(application="triage-assistant", async_share=0.5, today=T)["data"]
    batch = next(p for p in d["prices_used"] if p["price"] == "aoai_batch/global/discount")
    assert batch["verified"] is True and d["batch_saving_monthly"] == pytest.approx(621.74 * 0.25, abs=0.01)
