"""
In-memory store for the objects the server works on (databases, sampled
systems, fits). Tools pass short IDs such as "db_1" or "sys_2" between each
other instead of the objects themselves, and results never include raw arrays.
"""

import threading
from dataclasses import dataclass, field

from mcp.server.mcpserver.exceptions import ToolError

PREFIXES = {
    "database": "db",
    "discrete_system": "sys",
    "quadratic_system": "fit",
    "temperature_dependent_system": "tfit",
}


@dataclass
class Entry:
    id: str
    kind: str
    obj: object
    summary: dict = field(default_factory=dict)
    points: int = 0  # sampled points held, the measure of memory use


class Registry:
    """
    Thread-safe store of objects by ID, with a cap on the total number of
    sampled points held so a session cannot grow without bound.
    """

    def __init__(self, max_points_held):
        self.max_points_held = int(max_points_held)
        self._entries = {}
        self._counters = dict.fromkeys(PREFIXES, 0)
        self._lock = threading.Lock()

    def points_held(self):
        with self._lock:
            return sum(e.points for e in self._entries.values())

    def check_room(self, points):
        """Raise if adding `points` more sampled points would pass the cap."""
        held = self.points_held()
        if held + points > self.max_points_held:
            raise ToolError(
                f"this needs up to {points:,} sampled points, but {held:,} of the "
                f"{self.max_points_held:,} allowed are already held; drop objects "
                "you no longer need (see list_objects) or ask for fewer points"
            )

    def add(self, kind, obj, summary=None, points=0):
        """Store `obj` and return its new ID."""
        with self._lock:
            held = sum(e.points for e in self._entries.values())
            if held + points > self.max_points_held:
                raise ToolError(
                    f"storing {points:,} sampled points would pass the limit of "
                    f"{self.max_points_held:,} ({held:,} held); drop objects first"
                )
            self._counters[kind] += 1
            obj_id = f"{PREFIXES[kind]}_{self._counters[kind]}"
            self._entries[obj_id] = Entry(obj_id, kind, obj, dict(summary or {}), int(points))
            return obj_id

    def get(self, obj_id, kind):
        """The object stored under `obj_id`, which must be of `kind`."""
        with self._lock:
            entry = self._entries.get(obj_id)
            if entry is None or entry.kind != kind:
                available = sorted(e.id for e in self._entries.values() if e.kind == kind)
                what = kind.replace("_", " ")
                raise ToolError(
                    f"no {what} with ID {obj_id!r}; available: {available or 'none'}"
                )
            return entry.obj

    def get_one_of(self, obj_id, kinds):
        """(kind, object) stored under `obj_id`, which must be one of `kinds`."""
        with self._lock:
            entry = self._entries.get(obj_id)
            if entry is None or entry.kind not in kinds:
                available = sorted(e.id for e in self._entries.values() if e.kind in kinds)
                what = " or ".join(k.replace("_", " ") for k in kinds)
                raise ToolError(f"no {what} with ID {obj_id!r}; available: {available or 'none'}")
            return entry.kind, entry.obj

    def drop(self, obj_id):
        with self._lock:
            if obj_id not in self._entries:
                raise ToolError(f"no object with ID {obj_id!r}; available: {sorted(self._entries)}")
            del self._entries[obj_id]

    def entries(self):
        with self._lock:
            return list(self._entries.values())
