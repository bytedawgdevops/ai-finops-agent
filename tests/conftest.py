import os
import tempfile

# Tests always use their own synthetic store, never the real feeds in data/.
os.environ["FINOPS_DATA"] = tempfile.mkdtemp(prefix="finops-test-")

import pytest  # noqa: E402

from finops import pipeline, synth  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def store():
    """Build a seeded synthetic store once per session, so results repeat."""
    synth.main()
    pipeline.build()
