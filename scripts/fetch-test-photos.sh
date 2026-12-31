#!/usr/bin/env bash
# Downloads MediaPipe's public sample photos for tests/test_models.py. They are not committed.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p tests/photos
for f in portrait.jpg victory.jpg thumb_up.jpg; do
  [ -f "tests/photos/$f" ] || curl -fL --max-time 60 -o "tests/photos/$f" "https://storage.googleapis.com/mediapipe-assets/$f"
done
