"""Small exact-name provenance graph for the isolated P262 acceptance test."""

from collections import defaultdict, deque
import unicodedata


def _name_key(value):
    if not isinstance(value, str):
        raise TypeError("name must be a string")
    return " ".join(unicodedata.normalize("NFC", value).split()).casefold()


class ProvenanceGraph:
    """Directed provenance graph; child DERIVED_FROM parent."""

    def __init__(self):
        self.nodes = {}
        self.children = defaultdict(set)

    def add_node(self, node_id, name=None):
        if not isinstance(node_id, str) or not node_id:
            raise ValueError("node_id must be a non-empty string")
        if node_id in self.nodes:
            raise ValueError(f"duplicate node id: {node_id}")
        if name is not None:
            _name_key(name)
        self.nodes[node_id] = {"name": name, "status": "ACTIVE"}

    def add_edge(self, child, parent, kind):
        if kind != "DERIVED_FROM":
            raise ValueError(f"unsupported edge type: {kind}")
        if child not in self.nodes or parent not in self.nodes:
            raise KeyError("both edge endpoints must exist")
        self.children[parent].add(child)

    def status(self, node_id):
        return self.nodes[node_id]["status"]

    def revoke(self, node_id):
        if node_id not in self.nodes:
            raise KeyError(node_id)
        queue = deque([node_id])
        visited = set()
        while queue:
            current = queue.popleft()
            if current in visited:
                continue
            visited.add(current)
            self.nodes[current]["status"] = "REVOKED"
            queue.extend(self.children[current] - visited)
        return visited

    def resolve(self, name):
        key = _name_key(name)
        matches = [node_id for node_id, node in self.nodes.items()
                   if node["name"] is not None and _name_key(node["name"]) == key]
        if not matches:
            return {"status": "NOT_FOUND", "node_id": None, "matches": []}
        if len(matches) != 1:
            return {"status": "AMBIGUOUS", "node_id": None, "matches": sorted(matches)}
        node_id = matches[0]
        return {"status": "FOUND", "node_id": node_id, "matches": [node_id]}
