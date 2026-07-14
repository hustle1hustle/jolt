#!/bin/bash
# Build JoltMobile.xcframework (device + simulator) with UniFFI Swift bindings.
set -e
cd "$(dirname "$0")/.."   # workspace root (target/ lives here)

echo "==> iOS device (aarch64-apple-ios)"
cargo build --release --target aarch64-apple-ios -p jolt-mobile

echo "==> iOS simulator (aarch64-apple-ios-sim)"
cargo build --release --target aarch64-apple-ios-sim -p jolt-mobile

echo "==> UniFFI Swift bindings"
cargo run --release -p jolt-mobile --bin uniffi-bindgen -- generate \
    --library target/aarch64-apple-ios/release/libjolt_mobile.a \
    --language swift \
    --out-dir target/swift

mkdir -p target/headers
cp target/swift/jolt_mobileFFI.h target/headers/
# Keep the module map's unique name (NOT module.modulemap) so it doesn't collide
# with another UniFFI xcframework's include/module.modulemap in the same app.
# The app loads it explicitly via -fmodule-map-file (see project.yml).
cp target/swift/jolt_mobileFFI.modulemap target/headers/jolt_mobileFFI.modulemap

echo "==> XCFramework"
rm -rf target/JoltMobile.xcframework
xcodebuild -create-xcframework \
    -library target/aarch64-apple-ios/release/libjolt_mobile.a \
    -headers target/headers \
    -library target/aarch64-apple-ios-sim/release/libjolt_mobile.a \
    -headers target/headers \
    -output target/JoltMobile.xcframework

echo "Done:"
echo "  - target/JoltMobile.xcframework"
echo "  - target/swift/jolt_mobile.swift"
