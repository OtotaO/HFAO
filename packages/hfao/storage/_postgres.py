"""A psycopg connection that gives up on a server that stops answering.

SPEC §6.1, §16 Q-26.
"""

from __future__ import annotations

import time
from collections.abc import Generator
from typing import TYPE_CHECKING, Any, TypeVar

if TYPE_CHECKING:
    import psycopg

RV = TypeVar("RV")

# As long as sqlite3 waits for a locked database by default.
TIMEOUT_S = 5


def bounded_connection_class() -> type[psycopg.Connection[dict[str, Any]]]:
    """A function because psycopg is an optional extra (``hfao[postgres]``)."""
    import psycopg

    class BoundedConnection(psycopg.Connection[dict[str, Any]]):
        """Closes itself and raises once the server is silent for ``TIMEOUT_S``.

        TCP timeouts do not catch a stalled server or pooler whose kernel still
        acknowledges, and a ``statement_timeout`` cannot be set at connect time
        through PgBouncer, so the wait is bounded on this side.
        """

        def wait(self, gen: Generator[Any, Any, RV], *args: Any, **kwargs: Any) -> RV:
            return super().wait(self._bounded(gen), *args, **kwargs)

        def _bounded(self, gen: Generator[Any, Any, RV]) -> Generator[Any, Any, RV]:
            last_heard = time.monotonic()
            try:
                state = next(gen)
                while True:
                    # Falsy when the driver's poll interval passed without a byte.
                    ready = yield state
                    if ready:
                        last_heard = time.monotonic()
                    state = gen.send(ready)
                    if time.monotonic() - last_heard >= TIMEOUT_S:
                        self.close()
                        raise psycopg.OperationalError(
                            f"the server did not answer within {TIMEOUT_S} s"
                        )
            except StopIteration as done:
                return done.value

    return BoundedConnection
