"""The OISS version this lab writes, and the commit of the OISS repo it is pinned to.

OISS_REF must match the commit checked out at vendor/oiss; a test checks that. When you
move the submodule, update OISS_REF in the same commit.
"""

OISS_VERSION = "0.2"
OISS_TAG = "v0.2"
OISS_REF = "3fd1ba556b13312d203be4e9b75bc4f8e845d9d9"  # the commit tagged v0.2
OISS_REPO = "https://github.com/bcyong/oiss"
# Schema links use the release tag, the address OISS publishes in schemas/versions.json.
SCHEMA_BASE = f"https://raw.githubusercontent.com/bcyong/oiss/{OISS_TAG}/schemas/v{OISS_VERSION}"
