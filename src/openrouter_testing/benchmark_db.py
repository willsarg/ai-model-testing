"""Facade for the SQLite storage layer (see the ``db`` package).

Split into ``db.schema`` (schema + helpers + connect/init_db), ``db.classify``
(filename/row classification), and ``db.importer`` (JSONL import machinery).
This module re-exports all three so ``from openrouter_testing import benchmark_db``
and ``benchmark_db.<anything>`` keep working for every caller and test.
"""
from openrouter_testing.db.schema import *  # noqa: F401,F403
from openrouter_testing.db.classify import *  # noqa: F401,F403
from openrouter_testing.db.importer import *  # noqa: F401,F403
from openrouter_testing.db.schema import _warn_unclassified  # noqa: F401
