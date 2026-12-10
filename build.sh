#!/bin/bash
set -e

APP_NAME="CubeConverter"
APP_DIR="./${APP_NAME}.app"

rm -rf "$APP_DIR"
mkdir -p "$APP_DIR/Contents/MacOS" "$APP_DIR/Contents/Resources"

if [ -f "./AppIcon.icns" ]; then
    cp "./AppIcon.icns" "$APP_DIR/Contents/Resources/AppIcon.icns"
fi

cat << 'PLIST' > "$APP_DIR/Contents/Info.plist"
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleExecutable</key>
    <string>CubeConverter</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>CFBundleIdentifier</key>
    <string>com.cubeconverter.app</string>
    <key>CFBundleName</key>
    <string>CubeConverter</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>1.2</string>
    <key>CFBundleVersion</key>
    <string>3</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>CFBundleDocumentTypes</key>
    <array>
        <dict>
            <key>CFBundleTypeName</key>
            <string>Images</string>
            <key>CFBundleTypeRole</key>
            <string>Viewer</string>
            <key>LSItemContentTypes</key>
            <array>
                <string>public.tiff</string>
                <string>public.png</string>
                <string>public.jpeg</string>
                <string>public.folder</string>
                <string>public.image</string>
            </array>
        </dict>
    </array>
</dict>
</plist>
PLIST

swiftc -O "./main.swift" -o "$APP_DIR/Contents/MacOS/$APP_NAME" \
    -framework Cocoa \
    -framework Metal \
    -framework ImageIO \
    -framework CoreGraphics \
    -framework Accelerate \
    -framework AVFoundation

codesign --force --deep --sign - "$APP_DIR"
touch "$APP_DIR"

echo "Built ${APP_NAME}.app successfully."
