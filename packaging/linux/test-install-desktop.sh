#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/../.." && pwd)
work=$(mktemp -d)
trap 'rm -r -- "$work"' EXIT
export HOME="$work" XDG_CONFIG_HOME="$work/config" XDG_DATA_HOME="$work/应用 数据"
mkdir -p "$XDG_CONFIG_HOME" "$HOME/桌面"
printf 'XDG_DESKTOP_DIR="$HOME/桌面"\n' > "$XDG_CONFIG_HOME/user-dirs.dirs"

id=com.arualis.app
entry="$XDG_DATA_HOME/applications/$id.desktop"
shortcut="$HOME/桌面/Arualis.desktop"
installer="$root/packaging/linux/install-desktop.sh"
"$installer" /bin/true
[[ -f "$entry" && ! -e "$shortcut" ]]
"$installer" --desktop /bin/true
desktop-file-validate "$entry" "$shortcut"
[[ -x "$shortcut" ]]
cmp "$entry" "$shortcut"
grep -Fxq "StartupWMClass=$id" "$entry"

# A running shell may have cached a failed theme lookup before installation.
icon=$(sed -n 's/^Icon=//p' "$entry")
[[ "$icon" == "$XDG_DATA_HOME/"* ]] || {
    printf 'Expected a directly loadable icon, got %s\n' "$icon" >&2
    exit 1
}
cmp "$root/assets/brand/arualis-256.png" "$icon"
