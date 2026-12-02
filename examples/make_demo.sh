#!/bin/zsh
# demo_script.txt から架空の会議音声 src/demo_meeting.m4a を作る（macOS の say と ffmpeg を使用）
set -euo pipefail
cd "${0:A:h}/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
list="$tmp/list.txt"
ffmpeg -loglevel error -f lavfi -i anullsrc=r=22050:cl=mono -t 0.8 "$tmp/gap.wav"
i=0
grep -v '^#' examples/demo_script.txt | while IFS='|' read -r voice line; do
  [[ -z "$voice" ]] && continue
  i=$((i + 1))
  say -v "$voice" -o "$tmp/$i.aiff" "$line"
  ffmpeg -loglevel error -i "$tmp/$i.aiff" -ar 22050 -ac 1 "$tmp/$i.wav"
  print "file '$tmp/$i.wav'\nfile '$tmp/gap.wav'" >> "$list"
done
mkdir -p src
ffmpeg -loglevel error -y -f concat -safe 0 -i "$list" -c:a aac -b:a 64k src/demo_meeting.m4a
echo "作成: src/demo_meeting.m4a"
