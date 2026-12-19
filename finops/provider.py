"""Which model provider the agent uses, and whether it is set up (guide step 17).

The Claude Agent SDK runs a bundled Claude runtime that reads these environment variables, so switching
provider is configuration only; the agent loop, tools and guardrails don't change.

Microsoft Foundry (prototype default):
    CLAUDE_CODE_USE_FOUNDRY=1
    ANTHROPIC_FOUNDRY_RESOURCE=<resource name only, not a URL>   (or ANTHROPIC_FOUNDRY_BASE_URL for a
                                                                    custom domain or private endpoint)
    FINOPS_MODEL=<your Claude deployment name>                     (pin it: an unpinned alias may resolve
                                                                    to a model your resource lacks)
    Auth, in the runtime's order: ANTHROPIC_FOUNDRY_AUTH_TOKEN, then ANTHROPIC_FOUNDRY_API_KEY, then
    Microsoft Entra ID through the Azure default credential chain (az login locally, managed identity
    in Azure). Entra ID needs the Foundry User (formerly Azure AI User) or Cognitive Services User role
    on the Foundry resource, and stores no key.

Anthropic API (fallback): set the ANTHROPIC_API_KEY environment variable.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

AUTH_ORDER = ("ANTHROPIC_FOUNDRY_AUTH_TOKEN", "ANTHROPIC_FOUNDRY_API_KEY")  # gitleaks:allow (variable names)
PINNED_MODEL_VARS = (
    "FINOPS_MODEL",
    "ANTHROPIC_MODEL",
    "ANTHROPIC_DEFAULT_SONNET_MODEL",
    "ANTHROPIC_DEFAULT_OPUS_MODEL",
)


@dataclass
class Provider:
    name: str  # "foundry", "anthropic" or "none"
    ready: bool
    auth: str | None = None
    endpoint: str | None = None
    model: str | None = None
    problems: tuple[str, ...] = ()

    def describe(self) -> dict:
        """Safe to log: names, never secret values."""
        return {"provider": self.name, "auth": self.auth, "endpoint": self.endpoint, "model": self.model}


def _env(name: str, env) -> str:
    return (env.get(name) or "").strip()


def detect(env=None) -> Provider:
    env = os.environ if env is None else env
    model = next((_env(v, env) for v in PINNED_MODEL_VARS if _env(v, env)), None)
    if _env("CLAUDE_CODE_USE_FOUNDRY", env) == "1":
        resource, base_url = _env("ANTHROPIC_FOUNDRY_RESOURCE", env), _env("ANTHROPIC_FOUNDRY_BASE_URL", env)
        problems = []
        if resource and base_url:
            problems.append("set ANTHROPIC_FOUNDRY_RESOURCE or ANTHROPIC_FOUNDRY_BASE_URL, not both")
        if resource and ("." in resource or "/" in resource or ":" in resource):
            problems.append("ANTHROPIC_FOUNDRY_RESOURCE must be the resource name alone, not a URL or host name")
        if not resource and not base_url:
            problems.append("set ANTHROPIC_FOUNDRY_RESOURCE to your Foundry resource name")
        if base_url and not base_url.startswith("https://"):
            problems.append("ANTHROPIC_FOUNDRY_BASE_URL must start with https://")
        if not model:
            problems.append("pin the model: set FINOPS_MODEL to your Claude deployment name")
        auth = next((v for v in AUTH_ORDER if _env(v, env)), "entra_id_default_credential")
        endpoint = base_url or (f"https://{resource}.services.ai.azure.com/anthropic" if resource else None)
        return Provider("foundry", not problems, auth, endpoint, model, tuple(problems))
    if _env("ANTHROPIC_API_KEY", env):
        return Provider("anthropic", True, "ANTHROPIC_API_KEY", "https://api.anthropic.com", model)
    return Provider(
        "none",
        False,
        problems=("no model provider: set CLAUDE_CODE_USE_FOUNDRY=1 and the Foundry variables, or ANTHROPIC_API_KEY",),
    )


def configured(env=None) -> bool:
    return detect(env).ready


def main() -> int:
    """`python -m finops.provider`: show the provider setup without calling the model."""
    import json

    p = detect()
    print(json.dumps({**p.describe(), "ready": p.ready, "problems": list(p.problems)}, indent=1))
    return 0 if p.ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
