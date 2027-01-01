from dataclasses import dataclass

@dataclass(frozen=True)
class Item:
    name: str
    size: int

    def __post_init__(self):
        if self.size < 0:
            raise ValueError("negative item size")
