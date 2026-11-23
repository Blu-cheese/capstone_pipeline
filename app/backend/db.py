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
        _driver = GraphDatabase.driver(
            config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD))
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
    """Return the Neo4j version string, or None if unreachable."""
    try:
        rows = read("CALL dbms.components() YIELD versions, edition "
                    "RETURN versions[0] AS v, edition AS e")
        return f"{rows[0]['v']} {rows[0]['e']}"
    except Exception:
        return None
