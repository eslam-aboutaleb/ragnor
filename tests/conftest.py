"""Explicit configuration for optional tests against a disposable database."""

from __future__ import annotations

import os

import pytest

# Test modules that run against the single disposable PostgreSQL service
# (RAGNOR_TEST_DATABASE_URL). pytest-xdist runs modules on separate workers,
# and concurrent schema/type DDL from two workers against the same database
# races (duplicate key on pg_type). Pin them to one worker so their DDL is
# serialized; test_package_layout.py only manipulates the env var and stays
# parallel.
_SHARED_POSTGRES_MODULES = frozenset(
    {
        "test_hybrid_search_session_injection.py",
        "test_pgvector_strict_mode.py",
        "test_llamaindex_backends.py",
        "test_sdk_startup_clients.py",
        "test_postgres_sdk_host.py",
        "test_relational_failure_matrix.py",
        "test_postgres_job_outbox.py",
        "test_relational_outbox_portability.py",
        "test_postgres_security_lifecycle.py",
        "test_postgres_sql_migrations.py",
        "test_relational_process_matrix.py",
        "test_postgres_adapter_contract.py",
        "test_qdrant_postgres_publication.py",
        "test_postgres_process_outbox.py",
        "test_store_regressions_real_backends.py",
        "test_postgres_publication.py",
        "test_postgres_job_policy.py",
    }
)


def pytest_addoption(parser) -> None:
    parser.addoption(
        "--ragnor-test-database-url",
        action="store",
        default=None,
        help="URL of a disposable PostgreSQL/pgvector test database; never auto-detected",
    )


def pytest_configure(config) -> None:
    database_url = config.getoption("--ragnor-test-database-url")
    if database_url is not None:
        os.environ["RAGNOR_TEST_DATABASE_URL"] = database_url


def pytest_collection_modifyitems(items) -> None:
    for item in items:
        if item.path.name in _SHARED_POSTGRES_MODULES:
            item.add_marker(pytest.mark.xdist_group("shared-postgres"))
