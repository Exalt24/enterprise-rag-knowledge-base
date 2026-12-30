"""
Cloud Services Keep-Alive

Pings free-tier cloud services to prevent inactivity deletion:
- Qdrant Cloud: Suspends after 1 week, deletes after 4 weeks
- Redis Cloud: Deletes after 30 days

.github/workflows/keep-alive.yml runs it every 3 days.

Usage:
    python keep_alive.py

Exit code 1 when a ping fails, or when no service is configured at all: a run that pinged nothing
must not look like a working one.
"""

import os
import sys


def ping_qdrant(url: str, key: str) -> str:
    from qdrant_client import QdrantClient

    client = QdrantClient(url=url, api_key=key, timeout=30.0)
    return f"{len(client.get_collections().collections)} collection(s)"


def ping_redis(url: str) -> str:
    import redis

    client = redis.from_url(url, socket_timeout=30)
    client.ping()
    return f"{client.dbsize()} key(s)"


def run(env, qdrant=ping_qdrant, redis_ping=ping_redis) -> int:
    services = []
    if env.get("QDRANT_URL") and env.get("QDRANT_API_KEY"):
        services.append(("Qdrant", lambda: qdrant(env["QDRANT_URL"], env["QDRANT_API_KEY"])))
    else:
        print("[SKIP] Qdrant - no credentials set")
    if env.get("REDIS_URL"):
        services.append(("Redis", lambda: redis_ping(env["REDIS_URL"])))
    else:
        print("[SKIP] Redis - no URL set")
    if not services:
        print("[ERROR] nothing is configured, so nothing was kept alive")
        return 1
    failures = 0
    for name, ping in services:
        try:
            print(f"[OK] {name} alive - {ping()}")
        except Exception as e:
            # The message can carry the host, which is a secret in CI logs, so only the error type is printed.
            print(f"[ERROR] {name} ping failed: {type(e).__name__}")
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    sys.exit(run(os.environ))
