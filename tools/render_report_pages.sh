#!/usr/bin/env bash
# Build the report and render every page to PNG for a visual check: report/build/pages/page-N.png
set -uo pipefail
cd "$(dirname "$0")/.."
bash tools/build_report.sh || exit 1
rm -rf report/build/pages && mkdir -p report/build/pages
pdftoppm -r 70 -png report/build/main.pdf report/build/pages/page
ls report/build/pages
