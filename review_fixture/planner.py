from .items import Item

def select(items: list[Item], capacity: int) -> list[Item]:
    """Greedily accept whole items in order, skipping those that do not fit.
    The combined size of accepted items must never exceed capacity.
    """
    if capacity < 0:
        raise ValueError("negative capacity")
    accepted = []
    remaining = capacity
    for item in items:
        if item.size > remaining:
            continue
        accepted.append(item)
        remaining -= item.size
    return accepted
