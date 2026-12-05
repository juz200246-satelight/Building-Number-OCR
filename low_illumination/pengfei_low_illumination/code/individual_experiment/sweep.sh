#!/bin/bash
export TESSDATA_PREFIX=/usr/share/tesseract-ocr/5/tessdata
for H in 128 64 96 192 256; do
  start=$(date +%s)
  python3 run_lowlight_ocr.py --data "data/Low illumination" --manifest manifest.csv \
    --zerodce-code Zero-DCE/Zero-DCE_code --tesseract /opt/tess553/bin/tesseract \
    --height $H --out sweep/h$H > sweep/h$H.log 2>&1
  echo "h$H rc=$? secs=$(( $(date +%s) - start ))" >> sweep/progress.txt
done
echo ALLDONE >> sweep/progress.txt
