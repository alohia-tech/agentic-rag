import os

os.environ.setdefault("SUPABASE_URL", "http://localhost")
os.environ.setdefault("SUPABASE_ANON_KEY", "anon")
os.environ.setdefault("SUPABASE_JWT_SECRET", "test-secret")
os.environ.setdefault("LLM_API_KEY", "test-key")

import pytest


@pytest.fixture(autouse=True)
def clean_state():
    from app.main import app
    from tests.test_threads import STORE

    def reset():
        for table in STORE.values():
            table.clear()
        app.dependency_overrides.clear()

    reset()
    yield
    reset()
