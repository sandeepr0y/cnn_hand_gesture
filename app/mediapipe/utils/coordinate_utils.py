"""
coordinate_utils.py

Maps normalized MediaPipe landmark coordinates to screen pixel coordinates.
"""


def landmark_to_screen(landmark, screen_width, screen_height, margin=0):
    """
    Map a normalized (0..1) landmark's x/y to screen pixel coordinates,
    optionally reserving a margin around the frame edges so the cursor can
    reach every screen corner without requiring the hand to leave the
    camera's field of view.

    Parameters
    ----------
    landmark : object with .x and .y in [0, 1]
    screen_width, screen_height : int
    margin : float
        Fraction of the frame (0..0.4) to treat as "dead zone" on each
        edge, expanding the usable range to the full screen.
    """
    margin = max(0.0, min(margin, 0.45))

    x = (landmark.x - margin) / (1 - 2 * margin)
    y = (landmark.y - margin) / (1 - 2 * margin)

    x = min(max(x, 0.0), 1.0)
    y = min(max(y, 0.0), 1.0)

    return int(x * screen_width), int(y * screen_height)


def clamp(value, low, high):
    return max(low, min(value, high))
