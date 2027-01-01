"""Fail closed when a name is missing, ambiguous or revoked."""


def active_id(graph, name):
    match = graph.resolve(name)
    if match["status"] == "FOUND" and graph.status(match["node_id"]) == "ACTIVE":
        return match["node_id"]
    return None
