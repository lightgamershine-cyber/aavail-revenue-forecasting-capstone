#!/usr/bin/env bash
set -euo pipefail

pytest -v tests/test_api.py tests/test_model.py tests/test_logger.py