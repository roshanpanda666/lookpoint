#!/usr/bin/env bash
# Downloads MediaPipe's face and hand models (11 MB) and checks them.
set -euo pipefail
cd "$(dirname "$0")/../src/lookpoint/assets"
base=https://storage.googleapis.com/mediapipe-models
# Under another name until complete, so an interrupted download never looks finished.
get() {
  [ -f "$1" ] && return
  curl -fL --retry 3 --connect-timeout 15 --speed-limit 10000 --speed-time 15 -o "$1.part" "$base/$2"
  mv "$1.part" "$1"
}
get face_landmarker.task face_landmarker/face_landmarker/float16/1/face_landmarker.task
get hand_landmarker.task hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
sha256sum -c <<'SUMS'
64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff  face_landmarker.task
fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1  hand_landmarker.task
SUMS
