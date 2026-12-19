"""Step 17: model provider setup (Claude in Microsoft Foundry or the Anthropic API). Offline."""

import asyncio

from finops import agent, provider

FOUNDRY = {"CLAUDE_CODE_USE_FOUNDRY": "1", "ANTHROPIC_FOUNDRY_RESOURCE": "finops-ai", "FINOPS_MODEL": "claude-sonnet"}


def test_foundry_with_entra_id_needs_no_key():
    p = provider.detect(FOUNDRY)
    assert p.ready and p.name == "foundry" and p.auth == "entra_id_default_credential"
    assert p.endpoint == "https://finops-ai.services.ai.azure.com/anthropic" and p.model == "claude-sonnet"


def test_foundry_auth_precedence_and_nothing_secret_logged():
    bearer_var, portal_var = provider.AUTH_ORDER  # token first, then the portal API key
    p = provider.detect({**FOUNDRY, portal_var: "k-123", bearer_var: "t-456"})
    assert p.auth == bearer_var  # bearer token wins over the API key and Entra ID
    assert "k-123" not in str(p.describe()) and "t-456" not in str(p.describe())
    assert provider.detect({**FOUNDRY, portal_var: "k"}).auth == portal_var


def test_foundry_setup_problems_are_named():
    url = provider.detect({**FOUNDRY, "ANTHROPIC_FOUNDRY_RESOURCE": "https://finops-ai.services.ai.azure.com"})
    assert not url.ready and "resource name alone" in url.problems[0]
    unpinned = provider.detect({k: v for k, v in FOUNDRY.items() if k != "FINOPS_MODEL"})
    assert not unpinned.ready and "pin the model" in unpinned.problems[0]
    both = provider.detect({**FOUNDRY, "ANTHROPIC_FOUNDRY_BASE_URL": "https://x.example/anthropic"})
    assert not both.ready and "not both" in both.problems[0]
    assert not provider.detect({"CLAUDE_CODE_USE_FOUNDRY": "1", "FINOPS_MODEL": "m"}).ready


def test_custom_domain_base_url():
    env = {"CLAUDE_CODE_USE_FOUNDRY": "1", "ANTHROPIC_FOUNDRY_BASE_URL": "https://ai.internal.example/anthropic",
           "FINOPS_MODEL": "claude-sonnet"}  # fmt: skip
    p = provider.detect(env)
    assert p.ready and p.endpoint == "https://ai.internal.example/anthropic"


def test_anthropic_api_and_nothing_configured():
    assert provider.detect({"ANTHROPIC_API_KEY": "sk"}).name == "anthropic"
    none = provider.detect({})
    assert not none.ready and none.name == "none" and not provider.configured({})


# Without a provider the agent stops before any model call and says why
def test_agent_blocks_when_provider_missing(monkeypatch):
    for v in ("CLAUDE_CODE_USE_FOUNDRY", "ANTHROPIC_FOUNDRY_RESOURCE", *provider.AUTH_ORDER):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)  # gitleaks:allow (variable name)

    async def must_not_call(*a, **k):
        raise AssertionError("model was called")

    monkeypatch.setattr(agent, "_ask", must_not_call)
    run = asyncio.run(agent.answer("What did we spend?"))
    assert run.ending == "blocked" and "not set up" in run.answer and run.provider["provider"] == "none"


# The pinned deployment name reaches the SDK options; the tool server still gets no credentials
def test_options_use_pinned_model_and_keep_secrets_from_tools(monkeypatch):
    for k, v in {**FOUNDRY, "ANTHROPIC_FOUNDRY_API_KEY": "secret"}.items():
        monkeypatch.setenv(k, v)
    opts = agent._options(agent.Run("r", "qa"))
    assert opts.model == "claude-sonnet"
    tool_env = opts.mcp_servers["finops"]["env"]
    assert not any("FOUNDRY" in k or "ANTHROPIC" in k for k in tool_env)
