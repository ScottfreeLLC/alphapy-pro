# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Rules
- **Don't fabricate.** Flag genuine knowledge gaps instead of inventing an answer. This is not a license to stall — reason from the code and act; "not 100% certain" is not a blocker.
- After `uv pip install -e ".[dev]"`, the `alphapy` command works directly, so instructions for the user need no `uv run` or environment activation.

## Overview

AlphaPy is a domain-agnostic machine learning pipeline framework. It provides a flexible ML pipeline built on scikit-learn, pandas, and polars.

In v4.0.0 (2026-04-26), the trading/markets/Alfi stack was split off into the private `alphapy-finance` repo. See `CHANGELOG.md` and the `v3.1.1-monolith` tag for the pre-split state. Sibling consumers:

- `alphapy-finance` (private) — trading, markets, Alfi platform.
- `alphapy-sports` (private) — sports betting prediction.

Both consume `alphapy-pro` via local editable install (`{ path = "../alphapy-pro", editable = true }`).

## Common Development Commands

### Build and Installation
```bash
uv pip install -e ".[dev]"
```

### Running AlphaPy
```bash
alphapy
```

There is only one entry point (`alphapy`). The `mflow` entry point moved to `alphapy-finance`.

### Documentation
```bash
cd docs
make html
```

### Cleanup Utilities
```bash
./utils/cleanup_runs.sh
```

## Development Environment

- Python: 3.12+

## Branching Workflow

- **main**: Production
- **develop**: Development
- **feature branches**: From develop, merge back to develop
