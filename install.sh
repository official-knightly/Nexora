#!/usr/bin/env sh
set -eu
command -v python3 >/dev/null || { echo "Install Python 3.10+ first."; exit 1; }
root="${XDG_DATA_HOME:-$HOME/.local/share}/searchbot-cli"
mkdir -p "$root" "$HOME/.local/bin"
python3 -m venv "$root/venv"
"$root/venv/bin/python" -m pip install --upgrade pip
"$root/venv/bin/python" -m pip install "git+https://github.com/official-knightly/searchbot.git"
ln -sf "$root/venv/bin/searchbot" "$HOME/.local/bin/searchbot"
echo 'Installed. Add ~/.local/bin to PATH if needed, then run: searchbot'
