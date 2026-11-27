import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
  parser.addoption(
    "--profile-step",
    action="store_true",
    help=(
      "After the timed rounds, record a JAX profiler trace of a few steps "
      "to .benchmarks/profiles/<commit>, with a Perfetto trace."
    ),
  )
