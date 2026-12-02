"""The OISS version this lab writes, and the release of the OISS repo it is pinned to.

vendor/oiss is checked out at the release's tag, OISS_TAG. OISS_REF is the commit that tag
points to, and a test checks that the submodule is there. Each OISS release publishes its
schemas at an address that includes its tag, so `dataschema` points there. When you move
the submodule to a newer release, update all three in the same commit.
"""

OISS_VERSION = "0.3"
OISS_TAG = "v0.3"
OISS_REF = "46072989b7a6ce9fb184f269b47e5b7e53877e87"
OISS_REPO = "https://github.com/bcyong/oiss"
SCHEMA_BASE = f"https://raw.githubusercontent.com/bcyong/oiss/{OISS_TAG}/schemas/v{OISS_VERSION}"
