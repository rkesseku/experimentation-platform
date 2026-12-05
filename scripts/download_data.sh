#!/usr/bin/env bash
# Download the two public randomized experiments used by examples/real_data.py.
# Files land in data/raw/ (gitignored). Re-running skips files that already exist.
#
#  Criteo Uplift Prediction v2.1 (Diemert et al., 2018/2021), CC BY-NC-SA 4.0
#    ~311 MB gzip, 13,979,592 rows. Official mirror on Hugging Face (criteo/criteo-uplift).
#  Hillstrom MineThatData E-Mail Analytics challenge (2008), 64,000 rows,
#    published by Kevin Hillstrom for the challenge. No explicit licence; cite the blog post.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw

fetch() {
  local url="$1" out="$2"
  if [[ -s "$out" ]]; then echo "exists: $out"; return; fi
  echo "downloading $url"
  curl -L --fail --retry 3 -o "$out.part" "$url"
  mv "$out.part" "$out"
}

fetch "https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/criteo-research-uplift-v2.1.csv.gz" \
      data/raw/criteo-research-uplift-v2.1.csv.gz
fetch "http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv" \
      data/raw/hillstrom.csv
ls -l data/raw
