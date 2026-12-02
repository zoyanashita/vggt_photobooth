#!/bin/bash
# Start the VGGT photobooth for an exhibit: keeps the Mac awake, starts the booth,
# and opens the viewer full screen.
#
#   bash run_booth.sh                      # camera 0, vertical screen, side panel hidden
#   bash run_booth.sh --cams 1             # a different camera (see: python watchers.py --list-cams)
#   bash run_booth.sh --rotate-camera 90   # webcam mounted on its side
#   bash run_booth.sh --layout landscape   # horizontal screen
# Anything you add is passed to watchers.py and overrides the defaults below.
# To stop: press Ctrl+C in this window (Cmd+Q quits the full-screen browser).
cd "$(dirname "$0")"
source .venv/bin/activate

PORT=8080
URL="http://localhost:$PORT"

# Keep the display and Mac awake while the booth runs (released when this script ends).
caffeinate -dimsu -w $$ &

# Open the viewer once the server is answering.
(
  for _ in $(seq 1 120); do
    curl -s -o /dev/null "$URL" && break
    sleep 1
  done
  if [ -d "/Applications/Google Chrome.app" ]; then
    # Kiosk mode: true full screen, no address bar or tabs.
    open -na "Google Chrome" --args --kiosk --new-window "$URL"
  else
    open "$URL"
    echo "Tip: in Safari, press Ctrl+Cmd+F for full screen."
  fi
) &

python watchers.py --cams 0 --layout portrait --hide-panel --no-browser --port $PORT "$@"