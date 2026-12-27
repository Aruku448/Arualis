#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ANDROID_DIR="$ROOT_DIR/android"
export ANDROID_HOME="${ANDROID_HOME:-$HOME/Android/Sdk}"
export ANDROID_NDK_HOME="${ANDROID_NDK_HOME:-$ANDROID_HOME/ndk/27.2.12479018}"

JNI_OUT="$ANDROID_DIR/app/src/main/jniLibs"
mkdir -p "$JNI_OUT/arm64-v8a"

echo "[1/3] Cross-compiling libarualis.so (arm64-v8a, release)..."
(cd "$ROOT_DIR" && cargo ndk -t arm64-v8a -P 29 -o "$JNI_OUT" build --locked --lib --release)

echo "[2/3] Copying libc++_shared.so from NDK..."
LIBCXX="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so"
cp -f "$LIBCXX" "$JNI_OUT/arm64-v8a/libc++_shared.so"

MODE="${1:-debug}"
if [ "$MODE" = "release" ]; then
  GRADLE_TASK="assembleRelease"
  APK="$ANDROID_DIR/app/build/outputs/apk/release/app-release.apk"
else
  GRADLE_TASK="assembleDebug"
  APK="$ANDROID_DIR/app/build/outputs/apk/debug/app-debug.apk"
fi

echo "[3/3] Building APK with Gradle ($GRADLE_TASK)..."
(cd "$ANDROID_DIR" && ./gradlew "$GRADLE_TASK")

echo "Done! APK: $APK"
ls -lh "$APK"
