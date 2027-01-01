# Proves the kernels again: builds the theorems, prints the axioms of the main one, and runs the check on the files of
# the crate. In a clone of the repository, the check also reads the Go files. The exit code is 0 only when every kernel passes.
set -o pipefail
cd "$(dirname "$0")" && bash build.sh || exit 1
.lake/build/bin/check ../src/x86_gfni512.rs ../src/x86_gfni256.rs ../src/x86_avx512bw.rs ../src/x86_avx2.rs $(ls ../../../go/galois_gf256*_amd64.s 2> /dev/null) \
  | if [ "$1" = -v ]; then cat; else grep 'kernels pass\|do not$'; fi
