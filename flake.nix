{
  description = "code-smore - Offline neural Morse code (CW) decoder, sender, and character-recognition trainer";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" "x86_64-darwin" "aarch64-darwin" ];
      forAllSystems = f:
        nixpkgs.lib.genAttrs systems (system: f system (import nixpkgs { inherit system; }));

      cargoToml = nixpkgs.lib.importTOML ./Cargo.toml;

      # Native deps cpal/rodio/serialport link against, per platform.
      nativeDeps = pkgs:
        let inherit (pkgs) lib stdenv; in
        lib.optionals stdenv.hostPlatform.isLinux [
          pkgs.alsa-lib
          pkgs.udev
        ]
        ++ lib.optionals stdenv.hostPlatform.isDarwin [
          pkgs.darwin.apple_sdk.frameworks.AudioUnit
          pkgs.darwin.apple_sdk.frameworks.CoreAudio
        ];
    in
    {
      packages = forAllSystems (system: pkgs: {
        default = pkgs.rustPlatform.buildRustPackage {
          pname = cargoToml.package.name;
          version = cargoToml.package.version;

          src = self;
          cargoLock.lockFile = ./Cargo.lock;

          # pkg-config resolves alsa/libudev for the -sys build scripts.
          nativeBuildInputs = [ pkgs.pkg-config ];
          buildInputs = nativeDeps pkgs;

          # Root Cargo.lock does not vendor web/native/Cargo.lock, so skip
          # compiling the embedded wasm inside the offline Nix build sandbox.
          env.CODE_SMORE_SKIP_WASM_BUILD = "1";

          # The test suite expects audio/serial fixtures not present in the
          # build sandbox; building the binary does not need it.
          doCheck = false;

          meta = with pkgs.lib; {
            description = cargoToml.package.description;
            homepage = cargoToml.package.repository;
            license = licenses.mit;
            mainProgram = "code-smore";
          };
        };
      });

      devShells = forAllSystems (system: pkgs: {
        default = pkgs.mkShell {
          # pkg-config must be a *native* build input so its setup hook
          # populates PKG_CONFIG_PATH (a bare `nix shell` does not do this).
          nativeBuildInputs = [
            pkgs.pkg-config
          ];

          buildInputs = [
            # Rust toolchain (edition 2024 capable).
            pkgs.cargo
            pkgs.rustc
            pkgs.lld # provides lld/wasm-ld for linking wasm32-unknown-unknown
            pkgs.clippy
            pkgs.rustfmt
            pkgs.rust-analyzer

            # Helper tools invoked by the Justfile.
            pkgs.cargo-about
            pkgs.cargo-nextest
            pkgs.git-cliff
            pkgs.cargo-watch
            pkgs.nodejs # used by `just web-test` and `just web-serve`
            # NOTE: cargo-llvm-cov (used by `just test-coverage`) is omitted
            # because its nixpkgs build currently fails its test suite. Run
            # it on demand with: nix run nixpkgs#cargo-llvm-cov -- ...

            # `just` itself, so the recipes run inside the shell.
            pkgs.just
          ] ++ nativeDeps pkgs;

          env = {
            RUST_SRC_PATH = "${pkgs.rustPlatform.rustLibSrc}";
          };

          shellHook = ''
            echo "code-smore dev shell — run 'just build' or 'just help'"
          '';
        };
      });
    };
}
