"""ImageJ "Stack to Hyperstack" as a pure index mapping (no pixel data is moved).

Canonical hyperstack order is ImageJ's xyczt: c varies fastest, then z, then t.
The Order option names the order the planes were acquired in; its letters 3-5 run
from fastest to slowest.
"""
import numpy as np

ORDERS = ("xyczt(default)", "xyctz", "xyzct", "xyztc", "xytcz", "xytzc")
MODES = ("Composite", "Color", "Grayscale")
COMPOSITE, COLOR, GRAYSCALE = 1, 2, 3          # CompositeImage mode numbers
MAX_CHANNELS = 8                                # COMPOSITE with more channels becomes COLOR

RED, GREEN, BLUE = (255, 0, 0), (0, 255, 0), (0, 0, 255)
WHITE, CYAN, MAGENTA, YELLOW = (255, 255, 255), (0, 255, 255), (255, 0, 255), (255, 255, 0)
CHANNEL_COLORS = (RED, GREEN, BLUE, WHITE, CYAN, MAGENTA, YELLOW, WHITE)
GRAY = WHITE

STACK_REQUIRED = ("Stack to HyperStack", "Stack required")
SIZE_MISMATCH = ("HyperStack Converter", "channels x slices x frames <> stack size")


class HyperstackError(ValueError):
    def __init__(self, title, message):
        super().__init__(message)
        self.title = title
        self.message = message


def channel_color(i):
    """Default LUT colour of 0-based channel i (independent of the channel count)."""
    return CHANNEL_COLORS[i] if i < len(CHANNEL_COLORS) else GRAY


def order_index(order):
    """Index of a dialog Order string. 'xyczt' and 'default' are aliases of the default."""
    if isinstance(order, (int, np.integer)) and 0 <= order < len(ORDERS):
        return int(order)
    if order in ORDERS:
        return ORDERS.index(order)
    if order in ("xyczt", "default"):
        return 0
    raise ValueError(f"Unknown order {order!r}; expected one of {', '.join(ORDERS)}")


def mode_index(mode):
    """1/2/3 for a dialog Display Mode string (case-insensitive) or a mode number."""
    if isinstance(mode, (int, np.integer)) and mode in (COMPOSITE, COLOR, GRAYSCALE):
        return int(mode)
    names = [m.lower() for m in MODES]
    if isinstance(mode, str) and mode.lower() in names:
        return names.index(mode.lower()) + 1
    raise ValueError(f"Unknown display mode {mode!r}; expected one of {', '.join(MODES)}")


def effective_mode(mode, nc):
    return COLOR if mode == COMPOSITE and nc > MAX_CHANNELS else mode


def check_dims(stack_size, c, z, t):
    """ImageJ's validation, plus rejecting values < 1 (which ImageJ lets through)."""
    if stack_size <= 1:
        raise HyperstackError(*STACK_REQUIRED)
    if min(c, z, t) < 1 or c * z * t != stack_size:
        raise HyperstackError(*SIZE_MISMATCH)


def auto_size(stack_size, *known):
    """The one 'auto' dimension of a preset: stack_size divided by the product of the
    others. Raises like the dialog if it does not divide evenly."""
    n = 1
    for k in known:
        n *= k
    if n < 1 or stack_size % n:
        raise HyperstackError(*SIZE_MISMATCH)
    return stack_size // n


def reorder_map(order, nc, nz, nt):
    """Array m with m[canonical index] = source plane, for every plane (all 0-based)."""
    d1, d2, d3 = ORDERS[order_index(order)][2:5]
    k = np.arange(nc * nz * nt, dtype=np.int64)
    pos = {"c": k % nc, "z": (k // nc) % nz, "t": k // (nc * nz)}
    size = {"c": nc, "z": nz, "t": nt}
    return pos[d1] + pos[d2] * size[d1] + pos[d3] * size[d1] * size[d2]

