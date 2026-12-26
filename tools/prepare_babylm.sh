#!/bin/sh
# Prepare BabyLM stream mix, shell-only (Blood-native stack, zero Python):
# last 2% of each file -> babylm-heldout.txt (never trained), remaining
# 98% interleaved in 64KB blocks -> babylm-mix.txt for `blooduck stream`.
set -eu
cd "$(dirname "$0")/../data/babylm"
FILES="childes.train.txt open_subtitles.train.txt gutenberg.train.txt simple_wiki.train.txt bnc_spoken.train.txt switchboard.train.txt"
: > babylm-heldout.txt
for f in $FILES; do
  size=$(stat -c%s "$f")
  held=$((size / 50))
  train=$((size - held))
  tail -c "$held" "$f" >> babylm-heldout.txt
  echo "$f size=$size train=$train heldout=$held"
done
: > babylm-mix.txt
block=65536
off=0
while :; do
  wrote=0
  for f in $FILES; do
    size=$(stat -c%s "$f")
    train=$((size - size / 50))
    if [ "$off" -lt "$train" ]; then
      n=$block
      rem=$((train - off))
      [ "$rem" -lt "$n" ] && n=$rem
      tail -c +$((off + 1)) "$f" | head -c "$n" >> babylm-mix.txt
      wrote=1
    fi
  done
  [ "$wrote" -eq 0 ] && break
  off=$((off + block))
done
echo "mix bytes: $(stat -c%s babylm-mix.txt) heldout bytes: $(stat -c%s babylm-heldout.txt)"
