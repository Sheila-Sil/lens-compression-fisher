#!/usr/bin/env bash
# Bundle the data products of a full `scripts/reproduce.sh` run for archiving.
#
#   scripts/package_release.sh          writes dist/lenscomp-<version>-products.tar.gz
#
# Contents: trained learned-codec weights (data/models), the per-setting measurements
# (results/, results_population/), tables/ and figures/, plus a SHA-256 manifest.
# The 12,000-stamp training set (~370 MB) is left out: `python -m lenscomp train`
# regenerates it bit for bit from seed 0.
#
# Zenodo's GitHub integration archives only the source tree, so these git-ignored
# products do not reach that record. Upload this tarball as its own Zenodo record
# (or a new version of the software record made through the web form) and cite it
# in the Data availability section; see DATA_AVAILABILITY.md.
set -euo pipefail
cd "$(dirname "$0")/.."

VERSION=$(python -c "import tomllib; print(tomllib.load(open('pyproject.toml','rb'))['project']['version'])")
NAME="lenscomp-${VERSION}-products"
PARTS=(data/models results results_population tables figures)

for p in "${PARTS[@]}"; do
  [[ -e "$p" ]] || { echo "missing $p: run scripts/reproduce.sh first" >&2; exit 1; }
done

mkdir -p dist
find "${PARTS[@]}" -type f -print0 | sort -z | xargs -0 sha256sum > dist/MANIFEST.sha256
tar -czf "dist/${NAME}.tar.gz" --transform "s,^,${NAME}/," "${PARTS[@]}" -C dist MANIFEST.sha256
echo "dist/${NAME}.tar.gz ($(du -h "dist/${NAME}.tar.gz" | cut -f1)), $(wc -l < dist/MANIFEST.sha256) files"
