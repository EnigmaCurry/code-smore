set export

set shell := ["bash", "-cu"]
current_dir := `pwd`
RUST_LOG := "debug"
RUST_BACKTRACE := "1"
GIT_REMOTE := "origin"

# print help for Just targets
help:
    @just -l

# Install dependencies
deps:
    @echo
    @echo "Installing dependencies:"
    @echo
    cargo install --locked cargo-nextest
    cargo install --locked git-cliff
    cargo install --locked cargo-llvm-cov
    cargo install --locked cargo-license
    cargo install --locked cargo-zigbuild
    @echo
    @echo "All dependencies have been installed."
    @echo
    @echo 'Type `just run` to build and run the development binary, and specify any args after that.'
    @echo 'For example: `just run help`'
    @echo

# Install binary dependencies (gh-actions)
bin-deps:
    cargo binstall --no-confirm cargo-nextest
    cargo binstall --no-confirm git-cliff
    cargo binstall --no-confirm cargo-llvm-cov
    cargo binstall --no-confirm cargo-about
    cargo binstall --no-confirm cargo-zigbuild

# Build and run binary + args
[no-cd]
run *args:
    cargo run --manifest-path "${current_dir}/Cargo.toml" -- {{args}}

# Build + args
build *args: build-license
    RUSTFLAGS="-D warnings" cargo build {{args}}

# Build for Windows x86_64
build-windows *args: build-license
    rustup target add x86_64-pc-windows-gnu
    RUSTFLAGS="-D warnings" cargo build --target x86_64-pc-windows-gnu {{args}}

# Build for Linux ARM64
build-aarch64 *args: build-license
    rustup target add aarch64-unknown-linux-gnu
    cargo zigbuild --no-default-features --target aarch64-unknown-linux-gnu --release

# Build continuously on file change
build-watch *args:
    cargo watch -s "clear && cargo build {{args}}"

# Run tests
test *args:
    cargo nextest run {{args}}

# Run tests continuously on file change
test-watch *args:
    cargo watch -s "clear && cargo nextest run {{args}}"

# Run tests with verbose logging
test-verbose *args:
    RUST_TEST_THREADS=1 cargo nextest run --nocapture {{args}}

# Run tests continuously with verbose logging
test-watch-verbose *args:
    RUST_TEST_THREADS=1 cargo watch -s "clear && cargo nextest run --nocapture -- {{args}}"

# Build coverage report
test-coverage *args: clean
    cargo llvm-cov nextest {{args}}  && \
    cargo llvm-cov {{args}} report --html

# Continuously build coverage report and serve HTTP report
test-coverage-watch *args:
    cargo watch -s "clear && just test-coverage {{args}} && cd target/llvm-cov/html && python -m http.server"

# Run Clippy to report and fix lints
clippy *args:
    RUSTFLAGS="-D warnings" cargo clippy {{args}} --color=always 2>&1 --tests | less -R

# Bump release version and create PR branch
bump-version:
    @if [ -n "$(git status --porcelain)" ]; then echo "## Git status is not clean. Commit your changes before bumping version."; exit 1; fi
    @if [ "$(git symbolic-ref --short HEAD)" != "master" ]; then echo "## You may only bump the version from the master branch."; exit 1; fi
    source ./funcs.sh; \
    set -eo pipefail; \
    CURRENT_VERSION=$(grep -Po '^version = \K.*' Cargo.toml | sed -e 's/"//g' | head -1); \
    VERSION=$(git cliff --bumped-version | sed 's/^v//'); \
    echo; \
    (if git rev-parse v${VERSION} 2>/dev/null; then \
      echo "New version tag already exists: v${VERSION}" && \
      echo "If you need to re-do this release, delete the existing tag (git tag -d v${VERSION})" && \
      exit 1; \
     fi \
    ); \
    echo "## Current $(grep '^version =' Cargo.toml | head -1)"; \
    confirm yes "New version would be \"v${VERSION}\"" " -- Proceed?"; \
    git checkout -B release-v${VERSION}; \
    cargo set-version ${VERSION}; \
    sed -i "s/^VERSION=v.*$/VERSION=v${VERSION}/" README.md; \
    cargo update; \
    git add Cargo.toml Cargo.lock README.md; \
    git commit -m "release: v${VERSION}"; \
    echo "Bumped version: v${VERSION}"; \
    echo "Created new branch: release-v${VERSION}"; \
    echo "You should push this branch and create a PR for it."

# Tag and release a new version from master branch
release:
    @if [ -n "$(git status --porcelain)" ]; then echo "## Git status is not clean. Commit your changes before bumping version."; exit 1; fi
    @if [ "$(git symbolic-ref --short HEAD)" != "master" ]; then echo "## You may only release the master branch."; exit 1; fi
    git remote update;
    @if [[ "$(git status -uno)" != *"Your branch is up to date"* ]]; then echo "## Git branch is not in sync with git remote ${GIT_REMOTE}."; exit 1; fi;
    @set -eo pipefail; \
    source ./funcs.sh; \
    CURRENT_VERSION=$(grep -Po '^version = \K.*' Cargo.toml | sed -e 's/"//g' | head -1); \
    if git rev-parse "v${CURRENT_VERSION}" >/dev/null 2>&1; then echo "Tag already exists: v${CURRENT_VERSION}"; exit 1; fi; \
    if (git ls-remote --tags "${GIT_REMOTE}" | grep -q "refs/tags/v${CURRENT_VERSION}" >/dev/null 2>&1); then echo "Tag already exists on remote ${GIT_REMOTE}: v${CURRENT_VERSION}"; exit 1; fi; \
    cargo audit | less; \
    confirm yes "New tag will be \"v${CURRENT_VERSION}\"" " -- Proceed?"; \
    git tag "v${CURRENT_VERSION}"; \
    git push "${GIT_REMOTE}" tag "v${CURRENT_VERSION}";

# Build the web app: web/site is then a static site
web-build:
    rustup target add wasm32-unknown-unknown
    cd web/native && cargo build --release --locked
    cp web/native/target/wasm32-unknown-unknown/release/code_smore_web.wasm web/site/code_smore.wasm

# Test the web app (needs node)
web-test: web-build
    node --test web/test/*.mjs

# Serve the web app on localhost (needs node)
web-serve port="8080": web-build
    node web/serve.mjs {{port}}

# Build the Android release APK into dist/ (signed with ANDROID_KEYSTORE if set, else the debug key)
android-apk VERSION="":
    #!/usr/bin/env bash
    set -euo pipefail
    ver="{{VERSION}}"
    if [ -z "$ver" ]; then
      ver="$(awk -F'"' '/^version =/{print $2; exit}' Cargo.toml)"
    fi
    ver="${ver#v}"
    [ -n "$ver" ] || { echo "no version given, and none found in Cargo.toml" >&2; exit 1; }
    if [ -n "${ANDROID_HOME:-}" ] && [ ! -f android/local.properties ]; then
      echo "sdk.dir=$ANDROID_HOME" > android/local.properties
    fi
    # Gradle would look for a relative keystore in android/app, and knows nothing of ~.
    if [ -n "${ANDROID_KEYSTORE:-}" ]; then
      ANDROID_KEYSTORE="${ANDROID_KEYSTORE/#\~/$HOME}"
      [[ "$ANDROID_KEYSTORE" == /* ]] || ANDROID_KEYSTORE="$PWD/$ANDROID_KEYSTORE"
      export ANDROID_KEYSTORE
    fi
    (cd android && ./gradlew assembleRelease -PcodeSmoreVersionName="$ver")
    name="code-smore-v${ver}-android-arm64.apk"
    mkdir -p dist
    cp android/app/build/outputs/apk/release/app-release.apk "dist/$name"
    if command -v sha256sum >/dev/null 2>&1; then
      (cd dist && sha256sum "$name" > "$name.sha256")
    else
      (cd dist && shasum -a 256 "$name" > "$name.sha256")
    fi
    echo "packaged dist/$name"

# Make (or check) the Android release signing keystore, and offer to store it as GitHub Actions secrets
android-keystore KEYSTORE="":
    #!/usr/bin/env bash
    set -euo pipefail
    if [ -n "${JAVA_HOME:-}" ] && [ -x "$JAVA_HOME/bin/keytool" ]; then
      keytool="$JAVA_HOME/bin/keytool"
    elif command -v keytool >/dev/null 2>&1; then
      keytool="$(command -v keytool)"
    else
      echo "keytool not found: install a JDK, or set JAVA_HOME" >&2; exit 1
    fi
    keystore="{{KEYSTORE}}"
    keystore="${keystore:-$HOME/code-smore.jks}"
    keystore="${keystore/#\~/$HOME}"
    alias=code-smore
    read -rsp "Keystore password: " ANDROID_KEYSTORE_PASSWORD; echo
    export ANDROID_KEYSTORE_PASSWORD
    if [ -f "$keystore" ]; then
      "$keytool" -list -keystore "$keystore" -storepass:env ANDROID_KEYSTORE_PASSWORD -alias "$alias" >/dev/null \
        || { echo "wrong password, or no $alias key in $keystore" >&2; exit 1; }
      echo "using existing $keystore"
    else
      [ "${#ANDROID_KEYSTORE_PASSWORD}" -ge 6 ] || { echo "password needs 6+ characters" >&2; exit 1; }
      read -rsp "Again: " again; echo
      [ "$again" = "$ANDROID_KEYSTORE_PASSWORD" ] || { echo "passwords differ" >&2; exit 1; }
      # PKCS12 keystores use the store password for the key too.
      "$keytool" -genkeypair -keystore "$keystore" -alias "$alias" \
        -keyalg RSA -keysize 4096 -validity 10000 -dname CN=Code-Smore \
        -storepass:env ANDROID_KEYSTORE_PASSWORD
      chmod 600 "$keystore"
      echo "created $keystore; back it up: updates must be signed with the same key"
    fi
    if ! command -v gh >/dev/null 2>&1; then
      echo "gh not found: the keystore is at $keystore, and no secrets were set"
      exit 0
    fi
    repo="$(gh repo view --json nameWithOwner -q .nameWithOwner)" \
      || { echo "gh repo view failed; keystore kept at $keystore" >&2; exit 1; }
    read -rp "Store it as secrets of $repo? [y/N] " ok
    [ "$ok" = y ] || [ "$ok" = Y ] || exit 0
    base64 < "$keystore" | tr -d '\n' | gh secret set ANDROID_KEYSTORE_BASE64
    printf %s "$ANDROID_KEYSTORE_PASSWORD" | gh secret set ANDROID_KEYSTORE_PASSWORD
    printf %s "$ANDROID_KEYSTORE_PASSWORD" | gh secret set ANDROID_KEY_PASSWORD
    printf %s "$alias" | gh secret set ANDROID_KEY_ALIAS

# Clean all artifacts
clean *args: clean-profile
    cargo clean {{args}}

# Clean profile artifacts only
clean-profile:
    rm -rf *.profraw *.profdata

build-license:
	@bash -c "source funcs.sh && build_license"

copy-pi: build-aarch64
    scp target/aarch64-unknown-linux-gnu/release/code-smore streamdeck:
