#!/usr/bin/env bash

dir_semantiscan="${SEMANTISCAN_REPO_DIR:-.}"
dir_venv="${dir_semantiscan}/venv"

is_verbose=""
if [[ -n $1 && $1 == '-v' ]]; then
    is_verbose="-v"
fi

cd "${dir_semantiscan}"


source "${dir_venv}/bin/activate"

export SEMANTISCAN_TEST_PG_URL="postgresql://tester:tester@localhost:5432/postgres"
export LLMCORE_TEST_PG_HOST=127.0.0.1
export LLMCORE_TEST_PG_PORT=5432
export LLMCORE_TEST_PG_USER=tester
export LLMCORE_TEST_PG_PASSWORD=tester
export LLMCORE_TEST_PG_DATABASE=postgres

unset LLMCORE_SKIP_PG_TESTS

pytest ${is_verbose} tests/

deactivate
