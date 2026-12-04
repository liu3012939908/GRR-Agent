from __future__ import annotations


def propagation_limits(
    *, init_frame_idx: int, target_frame_indices: list[int] | None
) -> tuple[int | None, int | None]:
    """Return forward/reverse distances required to reach zero-based targets."""
    if target_frame_indices is None:
        return None, None
    targets = [int(index) for index in target_frame_indices if int(index) >= 0]
    return (
        max((index - init_frame_idx for index in targets if index > init_frame_idx), default=0),
        max((init_frame_idx - index for index in targets if index < init_frame_idx), default=0),
    )
