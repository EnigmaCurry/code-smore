# Development

## Install host dependencies

On Fedora:

```
sudo dnf install -y @development-tools @development-libs git openssh \
                    alsa-lib-devel pipewire-devel pipewire-utils \
                    clang-devel mingw64-gcc zig
```

On Debian / Ubuntu:

```
sudo apt update && \
sudo apt install -y build-essential git ssh libasound2-dev \
                    libpipewire-0.3-dev pipewire-bin libclang-dev \
                    mingw-w64-x86-64-dev pkg-config curl zig
```

## Install rust and cargo

```
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
. "$HOME/.cargo/env"
```

## Clone source repository

```
git clone git@github.com:EnigmaCurry/code-smore.git \
  ~/git/vendor/EnigmaCurry/code-smore
cd ~/git/vendor/EnigmaCurry/code-smore
```

## Install development dependencies

```
cargo install just
just deps
```

## Build and run development code-smore

To embed the WebAssembly web app for `code-smore serve` when building from a git
checkout, install the `wasm32-unknown-unknown` target once:

```
rustup target add wasm32-unknown-unknown
```

```
just run help
just run serve
just run [ARGS ...]
```

## Build release binary

```
just build --release
```

## Create development alias

```
## Add this to ~/.bashrc or equivalent:
alias code-smore='just -f ~/git/vendor/EnigmaCurry/code-smore/Justfile run'
alias h=code-smore
```

Now you can run `code-smore`, or simply `h`, from any directory, with
any arguments, and it will automatically rebuild from source, and then
run it with those args.

## Testing

This project has incomplete testing. [See the coverage of the latest
release](https://EnigmaCurry.github.io/code-smore/coverage/master/).

## Run tests

```
# Run all tests:
just test

# Run a single test:
just test test_cli_help

# Verbose logging (which normally would be hidden for passing tests)
just test-verbose test_cli_help

# Auto run tests on source change:
just test-watch
```

## Clippy

```
just clippy
just clippy --fix
```

## Release (Github actions)

### Bump release version and push new branch

The `bump-version` target will automatically update the version number
in Cargo.toml, Cargo.lock, and README.md as suggested by git-cliff.
This creates a new branch named `release-{VERSION}`, and automatically
checks it out. You just need to `git push` the branch:

```
just bump-version
# ... automatically checks out a new branch named release-{VERSION}

git push
```

### Make a new PR with the changeset

Branch protection is enabled, all changesets must come in the form of
a Pull Request. On GitHub, create a new Pull Request for the
`release-{VERSION}` branch into the master branch.

### Merge the PR and tag the release

Once the PR is merged, update your local repo, and run the release
target:

```
git checkout master
git pull
just release
```

New binaries will be automatically built by github actions, and a new
packaged release will be posted, with the Android APK
(`code-smore-v{VERSION}-android-arm64.apk`) and the web app to run
offline (`code-smore-v{VERSION}-web.zip`) among them.

### Android signing key (once)

The APK of a release is signed with a key that GitHub Actions has as
repository secrets. Set them up once, before the first release that has
an APK:

```
just android-keystore
```

This makes `~/code-smore.jks` (keep a backup of it and of its password)
and stores it with `gh secret set` as `ANDROID_KEYSTORE_BASE64`,
`ANDROID_KEYSTORE_PASSWORD`, `ANDROID_KEY_PASSWORD` and
`ANDROID_KEY_ALIAS`. See
[android/README.md](android/README.md#release-apk).

A tagged release of the upstream repository needs these secrets: without
them the workflow fails, rather than publish an APK signed with a debug
key, which no later release could be installed over. Forks, and runs
started by hand, sign with the debug key when the secrets are not set.

The release workflow can be started by hand on any branch or tag
(Actions → Release → Run workflow): it builds everything, the APK too,
and keeps it as artifacts of the run. Only the push of a tag releases
and publishes.
