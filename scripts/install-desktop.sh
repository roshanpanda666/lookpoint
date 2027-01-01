#!/usr/bin/env bash
# Puts Lookpoint into the application menu of this user. Nothing is installed system-wide,
# and nothing is downloaded.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"

# The launcher must name the program by its full path: the menu has no virtual environment.
binary="$here/.venv/bin/lookpoint"
if [ ! -x "$binary" ]; then
  binary="$(command -v lookpoint || true)"
fi
if [ ! -x "${binary:-}" ]; then
  echo "lookpoint is not installed yet. Run: uv sync --python /usr/bin/python3" >&2
  exit 1
fi

apps="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
icons="${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor/scalable/apps"
mkdir -p "$apps" "$icons"
# Quoted as the desktop entry format wants it, so that the folder may have spaces in its name.
quoted="$(printf %s "$binary" | sed 's/[\\`$"]/\\\\&/g')"
while IFS= read -r line; do
  case "$line" in
    Exec=*) printf 'Exec="%s" gui\n' "$quoted" ;;
    *) printf '%s\n' "$line" ;;
  esac
done < "$here/share/lookpoint.desktop" > "$apps/lookpoint.desktop"
chmod 644 "$apps/lookpoint.desktop"
cp "$here/share/lookpoint.svg" "$icons/lookpoint.svg"

if command -v desktop-file-validate >/dev/null; then
  desktop-file-validate "$apps/lookpoint.desktop" || echo "warning: the launcher did not validate" >&2
fi
if command -v update-desktop-database >/dev/null; then
  update-desktop-database "$apps" || true
fi
if command -v gtk-update-icon-cache >/dev/null; then
  gtk-update-icon-cache -f -t "${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor" >/dev/null 2>&1 || true
fi

echo "Installed $apps/lookpoint.desktop"
echo "Look for 'Lookpoint' in the application menu. Remove it again with:"
echo "  rm '$apps/lookpoint.desktop' '$icons/lookpoint.svg'"
