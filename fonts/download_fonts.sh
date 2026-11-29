#!/usr/bin/env bash
# Download the rendering fonts into fonts/ (they are not redistributed here).
#   DejaVu Sans (EN)            Bitstream Vera / DejaVu license
#   Noto Sans SC (ZH)           SIL OFL 1.1
#   Be Vietnam Pro (VI)         SIL OFL 1.1
#   Garuda, TLWG 0.7.3 (TH)     GPL-2 with font exception
#   Noto Sans Devanagari (HI)   SIL OFL 1.1
# With these files, EN/ZH/VI/TH renders are pixel-identical to the paper's
# images. The paper's exact Devanagari build is not available online; this
# version gives the same text layout with small anti-aliasing differences.
set -euo pipefail
cd "$(dirname "$0")"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
GF=https://raw.githubusercontent.com/google/fonts/main/ofl

curl -fL -o "$TMP/dejavu.tar.bz2" \
  https://github.com/dejavu-fonts/dejavu-fonts/releases/download/version_2_37/dejavu-fonts-ttf-2.37.tar.bz2
tar -xjf "$TMP/dejavu.tar.bz2" -C "$TMP"
cp "$TMP/dejavu-fonts-ttf-2.37/ttf/DejaVuSans.ttf" DejaVuSans.ttf

curl -fL -o "$TMP/tlwg.tar.xz" \
  https://github.com/tlwg/fonts-tlwg/releases/download/v0.7.3/ttf-tlwg-0.7.3.tar.xz
tar -xJf "$TMP/tlwg.tar.xz" -C "$TMP"
cp "$TMP/ttf-tlwg-0.7.3/Garuda.ttf" Garuda.ttf

curl -fL -o NotoSansSC-VariableFont_wght.ttf "$GF/notosanssc/NotoSansSC%5Bwght%5D.ttf"
curl -fL -o BeVietnamPro-Regular.ttf "$GF/bevietnampro/BeVietnamPro-Regular.ttf"
curl -fL -o "NotoSansDevanagari-VariableFont_wdth,wght.ttf" \
  "$GF/notosansdevanagari/NotoSansDevanagari%5Bwdth,wght%5D.ttf"

ls -l ./*.ttf
