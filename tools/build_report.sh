#!/usr/bin/env bash
# Compile report/main.tex the way Overleaf does (pdfLaTeX + BibTeX) and list warnings that matter.
# Usage (repo root, on the VM): bash tools/build_report.sh   -> report/build/main.pdf, report/build/main.log
set -uo pipefail
cd "$(dirname "$0")/../report"
mkdir -p build
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex > build/latexmk.out 2>&1
status=$?
echo "latexmk exit $status"
grep -nE '^!|Undefined|undefined|Overfull|multiply defined|Citation|Reference .* on page' build/main.log | sort -u | head -40
[ -f build/main.pdf ] && echo "pages: $(pdfinfo build/main.pdf 2>/dev/null | awk '/Pages/{print $2}')"
exit $status
