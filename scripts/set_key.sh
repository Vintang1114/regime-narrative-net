#!/bin/bash
# Save the Gemini API key in .env without showing it. Usage: make key
set -euo pipefail
env_file="${1:-.env}"
[ -f "$env_file" ] || cp .env.example "$env_file"
chmod 600 "$env_file"

echo "Paste your Gemini API key, then press Enter. Nothing will appear as you paste."
read -rs key
key="$(printf '%s' "$key" | tr -d "[:space:]\"'")"
key="${key#GEMINI_API_KEY=}"

if [ -z "$key" ]; then
  echo "Nothing was pasted, so nothing was saved. Run 'make key' again." >&2
  exit 1
fi
if [ "${#key}" -lt 20 ] || [[ "$key" =~ [^A-Za-z0-9._-] ]]; then
  echo "That does not look like an API key (${#key} characters), so nothing was saved." >&2
  exit 1
fi

tmp="$(mktemp "$env_file.XXXXXX")"          # created readable only by you
trap 'rm -f "$tmp"' EXIT
grep -v '^GEMINI_API_KEY=' "$env_file" > "$tmp" || true
printf 'GEMINI_API_KEY=%s\n' "$key" >> "$tmp"
mv "$tmp" "$env_file"
echo "Saved: a key of ${#key} characters is now in $env_file."
