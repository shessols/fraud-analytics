import pytest

from fraud_analytics.generate import generate
from fraud_analytics.sql_runner import connect


@pytest.fixture(scope="session")
def tables():
    # smaller population keeps the test run fast; patterns are still planted
    return generate(seed=7, n_customers=4_000)


@pytest.fixture(scope="session")
def con(tables):
    return connect(tables)
