#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/../.." && pwd)
id=com.arualis.app
data=${XDG_DATA_HOME:-"$HOME/.local/share"}
desktop=''
if [[ ${1:-} == --desktop ]]; then
    shift
    desktop=$(xdg-user-dir DESKTOP)
    if [[ "$desktop" != /* || ! -d "$desktop" || "$desktop" == "$HOME" ]]; then
        printf '无法确定桌面目录，请检查 XDG_DESKTOP_DIR。\n' >&2
        exit 1
    fi
fi
binary=${1:-"$root/target/release/arualis"}
if [[ ! -f "$binary" || ! -x "$binary" ]]; then
    printf '找不到可执行文件 %s，请先编译或传入 Arualis 路径。\n' "$binary" >&2
    exit 1
fi
IFS= read -r -d '' binary < <(realpath -ze -- "$binary")
if [[ "$binary" == *[=[:cntrl:]]* || "$data" != /* || "$data" == *[[:cntrl:]]* ]]; then
    printf '启动路径不能包含等号，XDG_DATA_HOME 必须是绝对路径，两者均不能包含控制字符。\n' >&2
    exit 1
fi

icons="$data/icons/hicolor"
for size in 16 24 32 64 128 256; do
    install -Dm644 "$root/assets/brand/arualis-$size.png" "$icons/${size}x$size/apps/$id.png"
done
install -Dm644 "$root/assets/brand/arualis.svg" "$icons/scalable/apps/$id.svg"

# A running shell can cache a theme miss. Give both launchers the PNG directly.
icon=$(printf '%s' "$icons/256x256/apps/$id.png" | sed 's/\\/\\\\/g')
# Escape quoted Exec arguments first, then desktop entry backslashes and field codes.
escaped=$(printf '%s' "$binary" | sed 's/[\\$"`]/\\&/g; s/\\/\\\\/g; s/%/%%/g')
# GIO checks argv[0] before expanding %% back into a literal percent.
prefix=''
if [[ "$binary" == *%* ]]; then prefix='/usr/bin/env -- '; fi
{
    sed '/^Exec=/d; /^Icon=/d' "$root/packaging/linux/$id.desktop"
    printf 'Icon=%s\n' "$icon"
    printf 'Exec=%s"%s" %%F\n' "$prefix" "$escaped"
} | install -Dm644 /dev/stdin "$data/applications/$id.desktop"
printf '已安装 %s\n' "$data/applications/$id.desktop"

if [[ -n "$desktop" ]]; then
    install -m755 "$data/applications/$id.desktop" "$desktop/Arualis.desktop"
    printf '已安装 %s\n' "$desktop/Arualis.desktop"
fi
