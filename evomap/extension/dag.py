"""
Airflow DAG: evomap extension maintenance scheduler.

Schedules:
  daily_maintenance_dag   — 03:00 UTC daily
    1. wiki_sync_task       — sync pages from nashsu into ProvenanceStore
    2. decay_task           — apply importance decay
    3. contradiction_task   — LLM contradiction scan
    4. orphan_task          — mark orphaned pages

  weekly_insight_dag      — 04:00 UTC Monday
    1. insight_task         — run WikiInsightRunner for configured topic pairs

Both DAGs call the evomap extension FastAPI endpoints (port 19829) so they
work regardless of whether evomap services (Neo4j, Qdrant) are running.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta

try:
    from airflow.decorators import dag, task
    import httpx
    AIRFLOW_AVAILABLE = True
except ImportError:
    AIRFLOW_AVAILABLE = False

EXTENSION_BASE = os.getenv("EVOMAP_EXTENSION_URL", "http://localhost:19829")
TIMEOUT = 300  # 5 min per task


if AIRFLOW_AVAILABLE:

    default_args = {
        "owner": "evomap",
        "retries": 1,
        "retry_delay": timedelta(minutes=5),
        "email_on_failure": False,
    }

    @dag(
        dag_id="evomap_daily_maintenance",
        description="Daily wiki sync, decay, contradiction scan, orphan detection",
        schedule="0 3 * * *",
        start_date=datetime(2026, 5, 1),
        catchup=False,
        default_args=default_args,
        tags=["evomap", "maintenance"],
    )
    def daily_maintenance_dag():

        @task()
        def run_maintenance():
            with httpx.Client(timeout=TIMEOUT) as client:
                r = client.post(
                    f"{EXTENSION_BASE}/maintenance/run",
                    json={"run_insights": False},
                )
                r.raise_for_status()
                return r.json()

        run_maintenance()

    @dag(
        dag_id="evomap_weekly_insights",
        description="Weekly multi-agent insight generation across wiki topic clusters",
        schedule="0 4 * * 1",  # Monday 04:00 UTC
        start_date=datetime(2026, 5, 1),
        catchup=False,
        default_args=default_args,
        tags=["evomap", "insight"],
    )
    def weekly_insight_dag():
        """
        Topic pairs are configured via EVOMAP_INSIGHT_TOPICS env var:
          "machine learning,knowledge graphs;transformer,attention;RAG,wiki"

        Each pair runs a full Hypothesis→Validate→Synthesize cycle.
        """

        @task()
        def run_full_with_insights():
            with httpx.Client(timeout=TIMEOUT) as client:
                r = client.post(
                    f"{EXTENSION_BASE}/maintenance/run",
                    json={"run_insights": True},
                )
                r.raise_for_status()
                return r.json()

        run_full_with_insights()

    daily_maintenance_dag()
    weekly_insight_dag()


else:
    # Standalone runner (no Airflow) — used for dev/testing
    async def run_maintenance_standalone(run_insights: bool = False) -> dict:
        import httpx
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            r = await client.post(
                f"{EXTENSION_BASE}/maintenance/run",
                json={"run_insights": run_insights},
            )
            r.raise_for_status()
            return r.json()


    async def run_insight_standalone(topic_a: str, topic_b: str) -> dict:
        import httpx
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            r = await client.post(
                f"{EXTENSION_BASE}/insights/run",
                json={"topic_a": topic_a, "topic_b": topic_b},
            )
            r.raise_for_status()
            return r.json()
