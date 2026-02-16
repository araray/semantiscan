#!/usr/bin/env bash

dir_semantiscan="."
dir_venv="${dir_semantiscan}/venv"

cd "${dir_semantiscan}"

source "${dir_venv}/bin/activate"

export SEMANTISCAN_TEST_PG_URL="postgresql://tester:tester@localhost:5432/postgres"
export LLMCORE_TEST_PG_HOST=127.0.0.1
export LLMCORE_TEST_PG_PORT=5432
export LLMCORE_TEST_PG_USER=tester
export LLMCORE_TEST_PG_PASSWORD=tester
export LLMCORE_TEST_PG_DATABASE=postgres

unset LLMCORE_SKIP_PG_TESTS

pytest tests/

deactivate
