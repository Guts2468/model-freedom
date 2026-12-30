def within_capacity(requested: int, remaining: int) -> bool:
    """Accept nonnegative requests up to and including the remaining capacity."""
    return 0 <= requested <= remaining
