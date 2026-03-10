#!/bin/zsh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# Use TeX Live binaries from MacTeX/BasicTeX first.
export PATH="/Library/TeX/texbin:$PATH"

MODE="${1:-build}"

case "$MODE" in
  clean)
    latexmk -C manuscript.tex
    ;;
  rebuild)
    latexmk -C manuscript.tex
    latexmk -pdf -interaction=nonstopmode -file-line-error manuscript.tex
    ;;
  build)
    latexmk -pdf -interaction=nonstopmode -file-line-error manuscript.tex
    ;;
  *)
    echo "Usage: $0 [build|clean|rebuild]"
    exit 1
    ;;
esac

