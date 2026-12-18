# Final report environment: Python for analysis/ and build_numbers.py, TeX Live with IEEEtran for paper/.
#   nix-shell --run 'python build_numbers.py && cd paper && latexmk -pdf main.tex'

let
  # Same nixpkgs pin as HW7-HW10, for reproducibility.
  pkgs = import (fetchTarball {
    url = "https://github.com/NixOS/nixpkgs/archive/e21fec321d73511849707a7585e4ea155ee4bf40.tar.gz";
    sha256 = "0r6yfqdpqkim3c546qa3gng4afc5cqxj83d4y2s0yfnqw3bx11lb";
  }) {};
in pkgs.mkShell {
  packages = [
    (pkgs.python3.withPackages (ps: with ps; [ torch numpy pandas scikit-learn matplotlib ]))
    (pkgs.texliveSmall.withPackages (ps: with ps; [ ieeetran latexmk cite booktabs multirow xcolor hyperref url courier times psnfss helvetic symbol ]))
  ];
}
