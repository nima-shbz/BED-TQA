"""Ranking functions see candidate metadata only. Use one permutation of action IDs."""

ROLES = ("join", "filter", "group_aggregate", "order", "projection")


def rank(actions, name):
    """Lower values sort first. All policies use the common tie order."""

    def priority(a):
        if name == "online":
            return ROLES.index(a["role"])
        if name == "type_only":
            return -a["p_type"]
        if name == "learned":
            return -a["p_learned"]
        if name == "custom":
            # Example new policy. Prioritize projected outputs, then use SQL role.
            # Replace this return statement to try another ordering.
            return (a["role"] != "projection", ROLES.index(a["role"]))
        raise ValueError(f"Unknown policy {name!r}")

    return [a["id"] for a in sorted(actions, key=lambda a: (priority(a), a["tie"]))]
