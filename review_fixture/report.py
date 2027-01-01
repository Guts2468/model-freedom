from .items import Item
from .planner import select

def plan_report(items: list[Item], capacity: int) -> dict:
    """Return the selected names and unused capacity in bytes."""
    selected = select(items, capacity)
    return {
        "names": [item.name for item in selected],
        "unused_bytes": capacity - sum(item.size for item in selected),
    }
