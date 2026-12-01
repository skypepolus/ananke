#!/bin/sh
# Builds the dashboard and wraps it in AnankeDashboard.app, which can be opened like any application.
#
#   app/AnankeDashboard/bundle.sh [OUTPUT_DIR]        (default: build/ next to this script)
#
# The window runs tools/ananke_dash.py of this checkout; its path is written into the bundle (ANANKE_DASH_SCRIPT),
# together with ANANKE_PYTHON, ANANKE_HOME and MYTH_OF_ER_HOME when they are set while bundling. Keep SwiftPM's build directory
# out of a synced folder (see SCRATCH below).
set -eu

here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
output=${1:-$here/build}
scratch=${SCRATCH:-/tmp/ananke-swift}
app="$output/AnankeDashboard.app"

swift build --package-path "$here" --scratch-path "$scratch" -c release
binary=$(swift build --package-path "$here" --scratch-path "$scratch" -c release --show-bin-path)/AnankeDashboard

rm -rf "$app"
mkdir -p "$app/Contents/MacOS"
cp "$binary" "$app/Contents/MacOS/AnankeDashboard"

# An environment value goes into the property list as an element; keep the text safe for XML.
escape() { printf '%s' "$1" | sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g'; }
environment="    <key>ANANKE_DASH_SCRIPT</key><string>$(escape "$root/tools/ananke_dash.py")</string>"
for name in ANANKE_PYTHON ANANKE_HOME MYTH_OF_ER_HOME; do
    eval "value=\${$name:-}"
    if [ -n "$value" ]; then
        environment="$environment
    <key>$name</key><string>$(escape "$value")</string>"
    fi
done

cat > "$app/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>AnankeDashboard</string>
  <key>CFBundleDisplayName</key><string>Ananke dashboard</string>
  <key>CFBundleIdentifier</key><string>org.myth-of-er.ananke-dashboard</string>
  <key>CFBundleExecutable</key><string>AnankeDashboard</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>LSMinimumSystemVersion</key><string>13.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>LSEnvironment</key>
  <dict>
$environment
  </dict>
</dict>
</plist>
EOF

codesign --force --sign - "$app" >/dev/null 2>&1 || echo "warning: could not sign $app; macOS may refuse to open it" >&2
echo "$app"
