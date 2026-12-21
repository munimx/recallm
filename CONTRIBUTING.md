# Contributing

Thanks for contributing to Recallm. Keep changes small, focused, and limited to one behavior at a time.

## Development setup

```bash
git clone https://github.com/munimx/recallm
cd recallm
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,redis]"
```

Use `fakeredis` for Redis backend tests; you should not need a real Redis server for the test suite. `tests/storage/test_redis_live.py` also runs against a real server when `RECALLM_REDIS_URL` is set (CI does this), e.g. `RECALLM_REDIS_URL=redis://localhost:6379/15 pytest tests/storage/test_redis_live.py`. It only deletes keys under its own random prefix.

## Run the checks

```bash
pytest                    # all tests
pytest tests/storage/     # storage tests only
mypy src/                 # type checking
ruff check src/ tests/    # linting
```

## Pull request requirements

- Include tests for new behavior.
- Run `pytest`, `mypy src/`, and `ruff check src/ tests/` before opening the PR.
- For bug fixes, include a regression test that fails before your fix and passes after.
- Keep PR scope tight: one problem, one focused solution.

## What makes a good PR

A good PR is small, easy to review, and does one thing well. Prefer clear names, straightforward control flow, and explicit tests over broad refactors.
