#!/usr/bin/env bash
# Usage: scripts/extract_nvda.sh <path to all_stocks_5yr.csv>
set -euo pipefail
SRC="$1"
awk -F, 'NR==1{print "date,open,high,low,close,volume"} $7=="NVDA"{print $1","$2","$3","$4","$5","$6}' "$SRC" > data/nvda.csv
wc -l data/nvda.csv
head -n 2 data/nvda.csv
tail -n 1 data/nvda.csv
