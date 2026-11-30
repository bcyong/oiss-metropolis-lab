"""The OISS version this lab writes, and the release of the OISS repo it is pinned to.

vendor/oiss is checked out at the release's tag, OISS_TAG. OISS_REF is the commit that tag
points to, and a test checks that the submodule is there. Each OISS release publishes its
schemas at an address that includes its tag, so `dataschema` points there. When you move
the submodule to a newer release, update all three in the same commit.
"""

OISS_VERSION = "0.2"
OISS_TAG = "v0.2"
OISS_REF = "3fd1ba556b13312d203be4e9b75bc4f8e845d9d9"
OISS_REPO = "https://github.com/bcyong/oiss"
SCHEMA_BASE = f"https://raw.githubusercontent.com/bcyong/oiss/{OISS_TAG}/schemas/v{OISS_VERSION}"
