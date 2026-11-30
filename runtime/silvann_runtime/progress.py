"""⭐ A PROMPT READ, SAID AS IT GOES (NN-232, ⚖ 2026-11-30 *"if we are reading in chunks from the gpu we can update at each
completed chunk and it will be fine. it can be as simple as "reading: xx/yy zz tok/s" at the top where we already do the
tok/s count"*): the turn reading a prompt sets what to tell (`reading`, ▶ session's `_prompt`), and each runtime's
`prefill` tells it the positions read as a chunk or a slice of them is done (`read`). It is the thread's own: a seat's
prompt, read on the seat's thread, tells its own turn, and a thread that reads none tells nothing."""
import contextlib
import threading

_HERE = threading.local()


@contextlib.contextmanager
def reading(on_read):
    """While it is open, `read(done)` on this thread calls `on_read(done)` — `on_read` None tells nothing."""
    before = getattr(_HERE, "on_read", None)
    _HERE.on_read = on_read
    try:
        yield
    finally:
        _HERE.on_read = before


def read(done):
    """`done` of this `prefill`'s positions read, told to the turn reading them. What it is told cannot fail the prompt:
    a turn whose stream went is still read to its end."""
    on_read = getattr(_HERE, "on_read", None)
    if on_read is None:
        return
    try:
        on_read(done)
    except Exception:                       # noqa: BLE001 — the reading said is the stream's, never the prompt's
        pass
