{ pkgs, lib, ... }:
let
  runtimeLibraries = with pkgs; [
    stdenv.cc.cc
    libuv
    zlib
  ];
in
{
  env.LD_LIBRARY_PATH =
    lib.makeLibraryPath runtimeLibraries
    + lib.optionalString pkgs.stdenv.isLinux ":/run/opengl-driver/lib";

  languages.python = {
    enable = true;
    package = pkgs.python312;
    uv = {
      enable = true;
      # Automatic sync would replace candidate wheels and remove optional GPU packages.
      sync.enable = false;
    };
  };

  # devenv test isolates its state, but the selected wheels live in the shell environment.
  enterTest = ''
    JAX_PLATFORMS=cpu "$DEVENV_DOTFILE/state/venv/bin/python" -m pytest -q
  '';
}
