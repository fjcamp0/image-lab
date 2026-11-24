#!/usr/bin/env bash
# Launch image-lab on macOS or Linux.
#
# Installs uv if it is missing (after asking), lets uv fetch Python and the exact
# dependency versions in uv.lock, and opens the app in the browser. Safe to run
# again: later starts reuse .venv and only take a few seconds.
set -euo pipefail

cd "$(dirname "$0")"

# The uv installer puts the binary here; a fresh install is not yet on PATH.
export PATH="${XDG_BIN_HOME:-$HOME/.local/bin}:$HOME/.cargo/bin:$PATH"

if ! command -v uv >/dev/null 2>&1; then
  echo "image-lab needs uv (https://docs.astral.sh/uv/) to install Python and its dependencies."
  read -r -p "Install uv now from astral.sh? [Y/n] " answer
  case "${answer:-Y}" in
    [Yy]*) ;;
    *) echo "Cancelled. Install uv yourself and run this script again."; exit 1 ;;
  esac
  if command -v curl >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
  elif command -v wget >/dev/null 2>&1; then
    wget -qO- https://astral.sh/uv/install.sh | sh
  else
    echo "Neither curl nor wget is available. Install uv by hand: https://docs.astral.sh/uv/"
    exit 1
  fi
fi

echo "Starting image-lab. The first start downloads the dependencies and can take a few minutes."
echo "Close this window or press Ctrl+C to stop the app."
# --frozen: install exactly what uv.lock pins, so every machine gives the same numbers.
exec uv run --frozen streamlit run app.py
