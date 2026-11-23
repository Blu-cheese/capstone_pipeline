"""
Neo4j access for the backend.

Reads go through read(), which opens a READ session and a managed read
transaction, so the server rejects any write clause. Writes exist only in the
chunk backfill script and in the (optional) upload path, and use write().
"""
from typing import Any, Dict, List, Optional

from neo4j import GraphDatabase, READ_ACCESS, WRITE_ACCESS

from . import config

_driver = None


def get_driver():
    global _driver
    if _driver is None:
        # Bounded timeouts: with Neo4j down, the default managed-transaction
        # retry (30 s) made every request hang before its 503. Fail in seconds.
        _driver = GraphDatabase.driver(
            config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD),
            connection_timeout=5, max_transaction_retry_time=5, connection_acquisition_timeout=10)
    return _driver


def close():
    global _driver
    if _driver is not None:
        _driver.close()
        _driver = None


def read(query: str, **params: Any) -> List[Dict]:
    with get_driver().session(default_access_mode=READ_ACCESS) as s:
        return s.execute_read(lambda tx: tx.run(query, **params).data())


def write(query: str, **params: Any) -> List[Dict]:
    with get_driver().session(default_access_mode=WRITE_ACCESS) as s:
        return s.execute_write(lambda tx: tx.run(query, **params).data())


def ping() -> Optional[str]:
    """Return the Neo4j version string, or None if unreachable. One auto-commit
    query, no retries, so /health answers in well under a second either way."""
    try:
        with get_driver().session(default_access_mode=READ_ACCESS) as s:
            rec = s.run("CALL dbms.components() YIELD versions, edition "
                        "RETURN versions[0] AS v, edition AS e").single()
        return f"{rec['v']} {rec['e']}"
    except Exception:
        return None
