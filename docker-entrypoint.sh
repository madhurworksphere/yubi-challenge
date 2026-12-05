#!/bin/sh
# Entry point: `test` runs the suite, anything else is passed to the CLI.
set -eu

case "${1:-}" in
  test)
    shift
    exec python -m pytest /app/tests -q "$@"
    ;;
  shell)
    exec /bin/sh
    ;;
  *)
    exec python -m bondlab "$@"
    ;;
esac
