#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
pandoc REPORT.md -f markdown+lists_without_preceding_blankline -s --embed-resources --css report.css -o REPORT.html --metadata pagetitle="Soup take-home report"
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --disable-gpu --no-pdf-header-footer \
  --print-to-pdf="$PWD/REPORT.pdf" "file://$PWD/REPORT.html" 2>/dev/null
mdls -name kMDItemNumberOfPages REPORT.pdf 2>/dev/null || true
