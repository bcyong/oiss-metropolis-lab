"""Who may see what: the caller's role sets the most sensitive OISS privacy class it can read.

OISS's privacy classes, least to most sensitive: operational, aggregate, anonymous_path,
restricted. Restricted (incidents and media evidence) is for named roles only, and an Evidence
record also lists the roles that may view it in accessRoles; a caller sees a clip only if its
role is in that list. Shopper paths are off unless a policy turns them on, so no role here
reads them by default.
"""

from __future__ import annotations

PRIVACY_ORDER = ["operational", "aggregate", "anonymous_path", "restricted"]

CLEARANCE = {
    "asset_protection": "restricted",
    "store_manager": "restricted",
    "department_manager": "aggregate",
    "store_associate": "aggregate",
    "agent": "aggregate",  # an agent acting for no named role
}

# The roles exercise 6's chunks name in accessRoles: the same pair as OISS's loss prevention clips.
EVIDENCE_ROLES = ["asset_protection", "store_manager"]


def allows(role: str, privacy: str, paths: bool = False) -> bool:
    """Whether a role may read a record of this privacy class."""
    if privacy == "anonymous_path" and not paths:
        return False
    cleared = CLEARANCE.get(role, "operational")
    return PRIVACY_ORDER.index(privacy) <= PRIVACY_ORDER.index(cleared)


def can_view(role: str, access_roles: list[str]) -> bool:
    """Whether a role may view an Evidence item: cleared for restricted and named in its accessRoles."""
    return allows(role, "restricted") and role in access_roles
