#!/usr/bin/env sh
# Serves this folder to this computer only, and opens the app in the browser. Ctrl+C stops it.
cd "$(dirname "$0")" || exit 1
if command -v node >/dev/null 2>&1; then
  exec node ./serve.mjs --open "$@"
elif command -v python3 >/dev/null 2>&1; then
  exec python3 ./serve.py --open "$@"
elif command -v python >/dev/null 2>&1 && python -c 'import sys; sys.exit(sys.version_info[0] != 3)' 2>/dev/null; then
  exec python ./serve.py --open "$@"
fi
echo "This needs Python 3 or Node.js to serve the app to your browser: install one of them and run this again." >&2
echo "Or serve this folder on localhost with any web server: see README.txt." >&2
exit 1
