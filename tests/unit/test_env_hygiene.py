"""Task 3.2 (builder's additions): no test can see a real Groq key from the developer's shell.

`conftest.py` removes `GROQ_API_KEY` before every test. The compose `tests` service never has it,
but a developer running `pytest` directly with the variable exported must not make a test (or a
subprocess it starts) a path to the real API.
"""

import os


def test_groq_key_is_not_in_the_test_environment() -> None:
    assert "GROQ_API_KEY" not in os.environ
