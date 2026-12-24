import pytest

from fraud_analytics.generate import generate
from fraud_analytics.sql_runner import connect


@pytest.fixture(scope="session")
def tables():
    # a different seed from the report, so the tests do not just replay its numbers
    return generate(seed=7, n_customers=10_000)


@pytest.fixture(scope="session")
def con(tables):
    return connect(tables)
