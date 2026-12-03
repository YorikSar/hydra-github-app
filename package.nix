{
  lib,
  rustPlatform,
  aws-lc,
  pkg-config,
}:
rustPlatform.buildRustPackage {
  name = "hydra-github-app";

  src = lib.fileset.toSource {
    root = ./.;
    fileset = lib.fileset.unions [
      ./Cargo.toml
      ./Cargo.lock
      ./src
    ];
  };

  buildInputs = [ aws-lc ];
  nativeBuildInputs = [ pkg-config ];

  cargoLock.lockFile = ./Cargo.lock;

  meta.mainProgram = "hydra-github-app";
}
