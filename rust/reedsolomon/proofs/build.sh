# Builds the proofs with the Lean release that the file lean-toolchain names. Prints the errors, and the axioms where a file asks for them.
cd "$(dirname "$0")" && mkdir -p .lake
command -v lake > /dev/null || PATH=$(ls -d ~/.elan/bin ~/.elan/toolchains/*"$(sed 's/.*://' lean-toolchain)"/bin 2> /dev/null | tail -1):$PATH
lake build "$@" > .lake/log.txt 2>&1; built=$?
grep -v '^trace\|^✔\|^ℹ\|^✖\|Replayed\|LEAN_PATH' .lake/log.txt | cut -c1-${WIDTH:-220} | head -${LINES_MAX:-70}
exit $built
