"""
smoothing.py

Exponential moving average smoothing used by the cursor and other
continuous gesture-driven values.
"""


def ema(previous, new, alpha):
    """
    Exponential moving average.

    Parameters
    ----------
    previous : float or None
        Previous smoothed value. If None, `new` is returned unchanged
        (first sample has nothing to smooth against).
    new : float
        Latest raw value.
    alpha : float
        Smoothing factor in [0, 1]. Higher alpha follows `new` more
        closely; lower alpha smooths more aggressively.
    """
    if previous is None:
        return new
    return previous + alpha * (new - previous)
