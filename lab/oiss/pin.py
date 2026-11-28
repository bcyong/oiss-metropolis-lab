"""The OISS version this lab writes, and the commit of the OISS repo it is pinned to.

OISS_REF must match the commit checked out at vendor/oiss; a test checks that. When you
move the submodule, update OISS_REF in the same commit.
"""

OISS_VERSION = "0.1"
OISS_REF = "be195b16dbca6b7f62591584b7ade99a4bdd9ac3"
OISS_REPO = "https://github.com/bcyong/oiss"
SCHEMA_BASE = f"https://raw.githubusercontent.com/bcyong/oiss/{OISS_REF}/schemas/v{OISS_VERSION}"
