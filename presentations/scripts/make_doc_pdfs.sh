#!/bin/bash
# Convert the project's Markdown documents to PDF (pandoc + lualatex, equations typeset).
#
#   bash presentations/scripts/make_doc_pdfs.sh      # from anywhere
#
# Needs: pandoc (conda env "docs": mamba create -n docs -c conda-forge pandoc) and
# TeX Live (module load texlive/2026). Fonts: DejaVu Serif / Sans / Sans Mono and
# DejaVu Math TeX Gyre, which cover the Unicode symbols used in the text (σ, χ², ₄, →);
# lualatex falls back to DejaVu Math TeX Gyre / DejaVu Sans for symbols the serif lacks (ℓ, ≲).
# Output: presentations/pdf/<name>.pdf
set -euo pipefail
module load texlive/2026 2>/dev/null || true
PANDOC=${PANDOC:-/gpfs/fs1/home/scrowel3/miniforge3/envs/docs/bin/pandoc}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
OUT="$ROOT/presentations/pdf"
mkdir -p "$OUT"
DOCS=(
  presentations/M6_ERROR_MODEL.md
  presentations/BACKGROUND_ABLATION.md
  presentations/ERROR_MODEL_COMPARISON.md
  presentations/FIGURE_CAPTIONS.md
  presentations/INVERSION_METHODS.md
  presentations/M3T_INVENTORY_EMULATION.md
  bayes_opt/RESIDUAL_INVESTIGATION.md
)
for d in "${DOCS[@]}"; do
  name=$(basename "$d" .md)
  echo "--- $d"
  (cd "$ROOT/$(dirname "$d")" && "$PANDOC" "$(basename "$d")" -f markdown -o "$OUT/$name.pdf" \
      --pdf-engine=lualatex --resource-path=. \
      -V mainfont="DejaVu Serif" -V sansfont="DejaVu Sans" -V monofont="DejaVu Sans Mono" \
      -V 'mainfontfallback=DejaVuMathTeXGyre.ttf:mode=harf' -V 'mainfontfallback=DejaVu Sans:mode=harf' \
      -V 'monofontfallback=DejaVu Sans:mode=harf' \
      -V mathfont="DejaVu Math TeX Gyre" -V geometry:margin=2cm -V fontsize=10pt \
      -V colorlinks=true -V linkcolor=blue -V urlcolor=blue)
done
ls -la "$OUT"
