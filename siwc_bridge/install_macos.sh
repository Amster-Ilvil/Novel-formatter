#!/bin/bash
# Only install official OpenAI DevKit at the pinned, reviewed SHA. No credentials transferred.
set -euo pipefail
if [[ "$(uname -s)" != "Darwin" ]]; then echo 'macOS required for Keychain login.' >&2; exit 2; fi
command -v git >/dev/null
command -v node >/dev/null
command -v npm >/dev/null
command -v swiftc >/dev/null || { echo 'Install Xcode Command Line Tools: xcode-select --install' >&2; exit 2; }
NODE_OK=$(node -p 'const [a,b] = process.versions.node.split(".").map(Number); (a>22 || (a===22 && b>=12)) ? "yes" : "no"')
if [[ "$NODE_OK" != "yes" ]]; then echo 'Node.js 22.12+ required' >&2; exit 2; fi
ROOT="$HOME/Library/Application Support/NovelFormatter"
DEVKIT="$ROOT/siwc-devkit"
PIN='0a36fefeb913055c8c7a1a29b63d82b96b2e841a'
mkdir -p "$ROOT"
if [[ ! -d "$DEVKIT/.git" ]]; then git clone https://github.com/openai/sign-in-with-chatgpt-devkit.git "$DEVKIT"; fi
cd "$DEVKIT"
git fetch --depth 1 origin "$PIN"
git checkout --detach "$PIN"
# Official SDK stays in its own directory with its original license and notices.
# OpenAI's public SIWC specification allows image inputs, but this pinned local
# SDK sample validates only string contents. Narrow, marked adaptation below
# extends the local SDK input validator without touching OAuth/token handling.
SCRIPTS_DIR="$(cd "$(dirname "$0")" && pwd)"
python3 "$SCRIPTS_DIR/enable_vision.py" "$DEVKIT"
npm ci --ignore-scripts --no-audit --no-fund
npm run build -w @siwc/local
swiftc -O "$SCRIPTS_DIR/keychain_crypto.swift" -o "$ROOT/siwc-keychain-crypto"
chmod 700 "$ROOT/siwc-keychain-crypto"
"$ROOT/siwc-keychain-crypto" check >/dev/null
printf 'SIWC bridge installed. Return to Novel Formatter > AI service settings > ChatGPT Subscription and sign in.\n'
