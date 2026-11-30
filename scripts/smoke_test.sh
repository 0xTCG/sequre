#!/usr/bin/env bash
# Smoke test of an installed Sequre release (the CI runs it on every platform after the build; it also runs against
# any install prefix). Run it from the repository root: it uses examples/addmul.codon and scripts/.
#
#   scripts/smoke_test.sh <install prefix> [<Sequre archive>]
#
# Checks (each prints "ok" or "FAIL" and a reason; the exit status is 1 if any failed):
#   machine-types   every binary of Sequre's in the install (the launcher, the shim, the plugins), and in the archive
#                   if given, is built for this machine (scripts/check_machine_types.sh)
#   launcher-files  sock.* files in the working directory survive `sequre --help` and `sequre build`
#   run             `sequre run examples/addmul.codon --local`, with the MHE setup (the alignment shim), prints
#                   the results and leaves no socket file behind
#   build           `sequre build examples/addmul.codon`: the launcher runs the codon and the plugin of its own install
#                   (it finds itself), naming the plugin as Codon spells it (its plugins directory canonical), and on
#                   x86-64 Linux the shim comes before libcodonrt in the binary's NEEDED list
#   build-numpy     a NumPy program (a matrix product, a matrix-vector product and a dot product: BLAS calls), built
#                   with `sequre build` and run in a clean environment, prints the right values: the binary links the
#                   library Codon's NumPy calls (on macOS the Accelerate framework, which the launcher adds)
#   one-load       the compiler runs each of Sequre's passes once in a program that imports the package, through the
#                   launcher and through the install's codon with --plugin=sequre (Codon loads a plugin again for each
#                   new spelling of its path); counted in the passes' timer lines (CODON_DEBUG=t)
#   other-plugin    the launcher warns of a Sequre plugin other than the one it passes where codon looks for one at
#                   `import sequre`: under codon's own prefix (SEQURE_PLUGIN_PATH set to a copy of the install's plugin
#                   directory) and beside the program (a copy named sequre), and not of the install's own
#   submodule       scripts/smoke_submodule.codon, which takes sequre from sequre.attributes and main from
#                   sequre.runtime and never imports the package, built and run with 3 parties: a product in a @sequre
#                   function gives the right value at every compute party (the compiler loads the module its rewrites
#                   call), and main initializes that module behind the program's own imports (in the LLVM of a build)
#   binary-N        the built binary, run directly in a clean environment (env -i: no LD_PRELOAD or CODON_PYTHON) with
#                   the MHE setup and N parties (3 and 4), prints the results and leaves no socket file behind
#   fixed-point-ring, fixed-point-field
#                   examples/fixed_point.codon, built once and run with 3 parties on the default modulus (the ring)
#                   and with --use-field: a fixed-point product (a truncation), a comparison, != and a division give
#                   the expected values at every compute party, and each party says which modulus it ran on
#   debug           scripts/smoke_debug.codon, a function under @debug run with 3 parties: the compiler pass finds
#                   its stdlib module, the checks pass where the function is right, report the planted bug at its
#                   statement, and a statement without a plaintext version is reported as unchecked (the compiler
#                   recovers from the failed type check and resolves the statements after it)
#   arithmetic      scripts/smoke_arithmetic.codon, built with -release and run in one process: known answers
#                   (literals, the same on every platform) for the limb division at several widths and shapes, its rare
#                   branches included, the operators on integers wider than 128 bits, the MPC field's product at 128,
#                   192 and 256 bits, Lattiseq's CRT reconstruction on both of its paths and a decode, BigFloat's
#                   operations, the exact encoder's roots of unity and bootstrapping's sine polynomial; every check
#                   must run and pass
#   shim            x86-64 Linux: shrinking and freeing over-aligned blocks leaves their neighbours intact
#   installer-*     with the archive given, scripts/install.sh: a download that fails (HTTP 404), a broken archive and
#                   an archive whose launcher does not run each stop it with a non-zero status and leave an existing
#                   install (a scratch one) as it was; with no terminal and the script on stdin (curl | bash) it
#                   completes and leaves shell profiles alone, and SEQURE_UPDATE_PATH=yes adds one PATH line; over
#                   an install of an earlier release it replaces Codon's stdlib and headers and Sequre's plugin, drops
#                   the seq plugin that release bundled, and keeps the user's files in the old plugin directory
#                   (moved to sequre.previous), but replaces a plugin whose only such entry is a lib/ of shared
#                   libraries; an install whose lib/codon is a symbolic link is refused, its target untouched. Every
#                   installer run gets a scratch HOME and a scratch install directory.
# Environment: SMOKE_TIMEOUT (seconds per program run, default 600), SMOKE_INSTALL_SH (the installer to test,
# default scripts/install.sh).
set -uo pipefail

if [ $# -lt 1 ] || [ $# -gt 2 ]; then
  echo "usage: $0 <install prefix> [<Sequre archive>]" >&2
  exit 2
fi
REPO=$(cd "$(dirname "$0")/.." && pwd -P)
PREFIX=$(cd "$1" && pwd -P) || exit 2
ARCHIVE=
if [ $# -eq 2 ]; then
  ARCHIVE=$(cd "$(dirname "$2")" && pwd -P)/$(basename "$2")
fi
SEQURE=$PREFIX/bin/sequre
TIMEOUT=${SMOKE_TIMEOUT:-600}
INSTALL_SH=${SMOKE_INSTALL_SH:-$REPO/scripts/install.sh}
OS=$(uname -s | awk '{print tolower($0)}')
PLATFORM=$OS-$(uname -m)
case "$OS" in
  darwin) DLL=dylib ;;
  *) DLL=so ;;
esac

WORK=$(mktemp -d "${TMPDIR:-/tmp}/sequre-smoke.XXXXXX")
WORK=$(cd "$WORK" && pwd -P)
trap 'rm -rf "$WORK"' EXIT
FAILED=0
ok() { echo "ok    $1${2:+: $2}"; }
fail() {
  echo "FAIL  $1: $2"
  FAILED=$((FAILED + 1))
}

# run_timeout <seconds> <command...>: runs the command in a process group of its own (a local run forks one process
# per party) and kills the group when the time is up. The watchdog has a group of its own too, so that killing it
# also ends its sleep. The command keeps the caller's standard input (<&0): bash gives a background command in a
# subshell /dev/null instead, even with job control on (bash 3.2, macOS's /bin/bash, does so in a pipeline too, which
# fed the installer of `installer-no-tty` an empty script).
run_timeout() {
  local limit=$1 pid dog rc
  shift
  set -m
  "$@" <&0 &
  pid=$!
  (
    sleep "$limit"
    kill -TERM -- -"$pid" 2> /dev/null
    sleep 5
    kill -KILL -- -"$pid" 2> /dev/null
  ) > /dev/null 2>&1 &
  dog=$!
  set +m
  wait "$pid"
  rc=$?
  kill -- -"$dog" 2> /dev/null
  wait "$dog" 2> /dev/null
  return $rc
}

# snapshot <dir>: a listing of every file's checksum and size, and every symlink's target, under dir (tar keeps an
# archive's modification times, so times cannot tell whether a file was replaced)
snapshot() {
  (
    cd "$1" || exit 1
    find . -type f -exec cksum {} + | sort -k3
    find . -type l | sort | while IFS= read -r l; do echo "$l -> $(readlink "$l")"; done
  )
}

# The socket files a local run left in directory $1 ("sock." and digits: the runtime's names)
run_sockets() { (cd "$1" && ls -1 | grep -E '^sock\.[0-9]+$' | tr '\n' ' '); }

# check_fixed_point <log> <parties>: every compute party printed the four results of examples/fixed_point.codon
check_fixed_point() {
  local want=$(($2 - 1)) line
  for line in 'product: [3.0, -9.0, 9.0, -0.0625]' 'greater: [0.0, 0.0, 0.0, 1.0]' 'differ: [1.0, 1.0, 0.0, 1.0]' \
      'quotient: [0.75, -0.5625, 1.0, -0.25]'; do
    [ "$(grep -c -F "$line" "$1")" -eq "$want" ] || return 1
  done
}

# check_results <log> <parties>: every compute party printed both results of examples/addmul.codon
check_results() {
  local want=$(($2 - 1)) a b
  a=$(grep -c 'addmul: 471' "$1")
  b=$(grep -c 'innerprod: 32' "$1")
  [ "$a" -eq "$want" ] && [ "$b" -eq "$want" ]
}

echo "Smoke test of $PREFIX ($PLATFORM)"

# machine-types (Codon's own files come from its release and are not checked here)
targets=("$PREFIX/bin/sequre" "$PREFIX/lib/codon/plugins/sequre")
[ -d "$PREFIX/lib/codon/plugins/seq" ] && targets+=("$PREFIX/lib/codon/plugins/seq")
[ -f "$PREFIX/lib/sequre_align64.so" ] && targets+=("$PREFIX/lib/sequre_align64.so")
[ -n "$ARCHIVE" ] && targets+=("$ARCHIVE")
if out=$(sh "$REPO/scripts/check_machine_types.sh" "$PLATFORM" "${targets[@]}" 2>&1); then
  ok machine-types "$(echo "$out" | tail -1)"
else
  echo "$out" | grep -v '^ok' | sed 's/^/      /'
  fail machine-types "binaries built for another machine"
fi

# launcher-files
D=$WORK/launcher-files
mkdir -p "$D"
echo "a,b" > "$D/sock.csv"
echo stray > "$D/sock.9999"
(cd "$D" && "$SEQURE" --help > help.txt 2>&1)
(cd "$D" && run_timeout "$TIMEOUT" env CODON_DEBUG=0 "$SEQURE" build "$REPO/examples/addmul.codon" -o "$D/addmul" \
  > build.txt 2>&1 < /dev/null)
if [ "$(cat "$D/sock.csv" 2> /dev/null)" = "a,b" ] && [ "$(cat "$D/sock.9999" 2> /dev/null)" = stray ]; then
  ok launcher-files "sock.csv and sock.9999 kept"
else
  fail launcher-files "sock.csv or sock.9999 deleted by \`sequre --help\` or \`sequre build\`"
fi

# run
D=$WORK/run
mkdir -p "$D"
echo "a,b" > "$D/sock.csv"
(cd "$D" && run_timeout "$TIMEOUT" env SEQURE_CP_COUNT=3 "$SEQURE" run "$REPO/examples/addmul.codon" --local \
  > log.txt 2>&1 < /dev/null)
rc=$?
if [ $rc -ne 0 ] || ! check_results "$D/log.txt" 3; then
  tail -20 "$D/log.txt" | sed 's/^/      /'
  fail run "exit status $rc"
elif [ -n "$(run_sockets "$D")" ] || [ ! -f "$D/sock.csv" ]; then
  fail run "socket files left: $(run_sockets "$D") (sock.csv present: $([ -f "$D/sock.csv" ] && echo yes || echo no))"
else
  ok run "results from every compute party, no socket file left"
fi

# build
D=$WORK/build
mkdir -p "$D"
BIN=$D/addmul
(cd "$D" && run_timeout "$TIMEOUT" env CODON_DEBUG=0 SEQURE_TRACE_ARGS=1 "$SEQURE" build "$REPO/examples/addmul.codon" \
  -o "$BIN" > build.txt 2>&1 < /dev/null)
rc=$?
if [ $rc -ne 0 ] || [ ! -x "$BIN" ]; then
  tail -20 "$D/build.txt" | sed 's/^/      /'
  fail build "exit status $rc"
  BIN=
elif ! grep -q -F "sequre: exec $PREFIX/bin/codon build " "$D/build.txt" ||
     ! grep -q -F -- "--plugin=$(cd "$PREFIX/lib/codon/plugins" && pwd -P)/sequre " "$D/build.txt"; then
  fail build "the launcher did not run its own install's codon and plugin: $(grep 'sequre: exec' "$D/build.txt" | cut -c1-200)"
elif [ "$PLATFORM" = "linux-x86_64" ] && command -v readelf > /dev/null 2>&1; then
  needed=$(readelf -d "$BIN" | awk '/NEEDED/ { gsub(/[][]/, "", $NF); print $NF }' | tr '\n' ' ')
  case " $needed" in
    *" sequre_align64.so "*"libcodonrt.so"*) ok build "NEEDED: $needed" ;;
    *) fail build "the alignment shim is not ahead of libcodonrt.so in NEEDED: $needed" ;;
  esac
else
  ok build
fi

# build-numpy
D=$WORK/build-numpy
mkdir -p "$D"
cat > "$D/blas.codon" << 'EOF'
import numpy as np

a = np.arange(6, dtype=float).reshape(2, 3)
b = np.arange(6, dtype=float).reshape(3, 2)
c = a @ b                                                         # a matrix product (gemm)
v = a @ np.ones(3)                                                # a matrix-vector product (gemv)
d = np.dot(np.arange(3, dtype=float), np.arange(3, dtype=float))  # a dot product (dot)
print(f"build-numpy: {int(c[0, 0])} {int(c[0, 1])} {int(c[1, 0])} {int(c[1, 1])} {int(v[0])} {int(v[1])} {int(d)}")
EOF
(cd "$D" && run_timeout "$TIMEOUT" env CODON_DEBUG=0 "$SEQURE" build "$D/blas.codon" -o "$D/blas" > build.txt 2>&1 < /dev/null)
rc=$?
if [ $rc -ne 0 ] || [ ! -x "$D/blas" ]; then
  tail -10 "$D/build.txt" | sed 's/^/      /'
  fail build-numpy "the program did not build (exit status $rc)"
else
  (cd "$D" && run_timeout "$TIMEOUT" env -i HOME="$HOME" PATH=/usr/bin:/bin "$D/blas" > log.txt 2>&1 < /dev/null)
  rc=$?
  if [ $rc -ne 0 ] || ! grep -q -x 'build-numpy: 10 13 28 40 3 12 5' "$D/log.txt"; then
    tail -10 "$D/log.txt" | sed 's/^/      /'
    fail build-numpy "exit status $rc; expected the line 'build-numpy: 10 13 28 40 3 12 5'"
  else
    ok build-numpy "the binary links NumPy's BLAS and computes in a clean environment"
  fi
fi

# one-load
D=$WORK/one-load
mkdir -p "$D"
printf 'from sequre import sequre\nprint("loaded")\n' > "$D/load.codon"
(cd "$D" && run_timeout "$TIMEOUT" env CODON_DEBUG=t "$SEQURE" build -llvm load.codon -o launcher.ll \
  > launcher.txt 2>&1 < /dev/null)
launcher_rc=$?
(cd "$D" && run_timeout "$TIMEOUT" env CODON_DEBUG=t "$PREFIX/bin/codon" build -llvm -numerics=c \
  --disable-opt=core-pythonic-list-addition-opt --plugin=sequre load.codon -o bare.ll > bare.txt 2>&1 < /dev/null)
bare_rc=$?
counts=
for log in launcher bare; do
  for pass in sequre-debugger sequre-mhe-opt sequre-expressiveness-transformation; do
    n=$(grep -c -E "ir pass +: $pass = " "$D/$log.txt")
    [ "$n" -eq 1 ] || counts="$counts $log: $pass ran $n times;"
  done
done
if [ $launcher_rc -ne 0 ] || [ $bare_rc -ne 0 ]; then
  tail -5 "$D/launcher.txt" "$D/bare.txt" | sed 's/^/      /'
  fail one-load "the program did not compile (exit status $launcher_rc through the launcher, $bare_rc bare)"
elif [ -n "$counts" ]; then
  fail one-load "${counts# }"
else
  ok one-load "each Sequre pass ran once, through the launcher and through codon --plugin=sequre"
fi

# other-plugin
D=$WORK/other-plugin
mkdir -p "$D/plugin"
cp "$PREFIX/lib/codon/plugins/sequre/plugin.toml" "$D/plugin/"
ln -s "$PREFIX/lib/codon/plugins/sequre/stdlib" "$D/plugin/stdlib"
ln -s "$PREFIX/lib/codon/plugins/sequre/build" "$D/plugin/build"
(cd "$D" && run_timeout "$TIMEOUT" env CODON_DEBUG=0 SEQURE_PLUGIN_PATH="$D/plugin" "$SEQURE" build -llvm \
  "$WORK/one-load/load.codon" -o "$D/load.ll" > log.txt 2>&1 < /dev/null)
rc=$?
# A copy of the plugin directory named sequre beside a program (a checkout built in place), which needs no Sequre
mkdir -p "$D/beside/sequre"
cp "$D/plugin/plugin.toml" "$D/beside/sequre/"
ln -s "$PREFIX/lib/codon/plugins/sequre/stdlib" "$D/beside/sequre/stdlib"
ln -s "$PREFIX/lib/codon/plugins/sequre/build" "$D/beside/sequre/build"
echo 'print("beside")' > "$D/beside/beside.codon"
(cd "$D/beside" && run_timeout "$TIMEOUT" env CODON_DEBUG=0 "$SEQURE" build -llvm beside.codon -o beside.ll \
  > log.txt 2>&1 < /dev/null)
beside_rc=$?
warning="warning: codon's own prefix holds another Sequre plugin"
beside_warning="warning: the program's directory holds another Sequre plugin"
if [ $rc -ne 0 ] || ! grep -q -F "$warning" "$D/log.txt"; then
  tail -5 "$D/log.txt" | sed 's/^/      /'
  fail other-plugin "no warning for a second plugin under codon's prefix (exit status $rc)"
elif [ $beside_rc -ne 0 ] || ! grep -q -F "$beside_warning" "$D/beside/log.txt"; then
  tail -5 "$D/beside/log.txt" | sed 's/^/      /'
  fail other-plugin "no warning for a second plugin beside the program (exit status $beside_rc)"
elif grep -q -F "another Sequre plugin" "$WORK/build/build.txt"; then
  fail other-plugin "a warning for the install's own plugin"
else
  ok other-plugin "warned of the second plugin under codon's prefix and beside the program, not of the install's own"
fi

# submodule
D=$WORK/submodule
mkdir -p "$D"
(cd "$D" && run_timeout "$TIMEOUT" env CODON_DEBUG=0 "$SEQURE" build "$REPO/scripts/smoke_submodule.codon" \
  -o "$D/submodule" > build.txt 2>&1 < /dev/null)
rc=$?
if [ $rc -ne 0 ] || [ ! -x "$D/submodule" ]; then
  tail -10 "$D/build.txt" | sed 's/^/      /'
  fail submodule "the program did not build (exit status $rc)"
else
  (cd "$D" && run_timeout "$TIMEOUT" env SEQURE_CP_COUNT=3 "$D/submodule" --local --skip-mhe-setup \
    > log.txt 2>&1 < /dev/null)
  rc=$?
  # The order of the modules main initializes (their import functions, in the LLVM of a debug build, which keeps the
  # calls): the module the compiler imports goes behind the program's own imports, which initialize what it imports
  (cd "$D" && run_timeout "$TIMEOUT" env CODON_DEBUG=0 "$SEQURE" build -llvm "$REPO/scripts/smoke_submodule.codon" \
    -o "$D/submodule.ll" > build-llvm.txt 2>&1 < /dev/null)
  order=$(awk '/^define .*@main\.0\(/ { f = 1 } f && /^}/ { exit } f' "$D/submodule.ll" 2> /dev/null |
    grep -o '_import_[A-Za-z0-9_]*_call' | sed -e 's/^_import_//' -e 's/_[0-9]*_call$//' | tr '\n' ' ')
  if [ $rc -ne 0 ] || [ "$(grep -c 'submodule: ok' "$D/log.txt")" -ne 2 ]; then
    grep -E 'submodule:|Error' "$D/log.txt" | head -10 | sed 's/^/      /'
    fail submodule "exit status $rc"
  else
    case "$order" in
      *" "*types_internal" ")
        ok submodule "built without the package, the product right at every compute party, sequre.types.internal initialized last: $order" ;;
      *)
        fail submodule "main does not initialize sequre.types.internal behind the program's imports: ${order:-no import calls found}" ;;
    esac
  fi
fi

# fixed-point-ring, fixed-point-field
D=$WORK/fixed-point
mkdir -p "$D"
FP_BIN=$D/fixed_point
(cd "$D" && run_timeout "$TIMEOUT" env CODON_DEBUG=0 "$SEQURE" build "$REPO/examples/fixed_point.codon" -o "$FP_BIN" \
  > build.txt 2>&1 < /dev/null)
rc=$?
for modulus in ring field; do
  check=fixed-point-$modulus
  if [ $rc -ne 0 ] || [ ! -x "$FP_BIN" ]; then
    tail -10 "$D/build.txt" | sed 's/^/      /'
    fail "$check" "the example did not build (exit status $rc)"
    continue
  fi
  flag=
  [ "$modulus" = field ] && flag=--use-field
  (cd "$D" && run_timeout "$TIMEOUT" env SEQURE_CP_COUNT=3 "$FP_BIN" --local --skip-mhe-setup $flag \
    > "log-$modulus.txt" 2>&1 < /dev/null)
  run_rc=$?
  if [ $run_rc -ne 0 ] || ! check_fixed_point "$D/log-$modulus.txt" 3; then
    tail -20 "$D/log-$modulus.txt" | sed 's/^/      /'
    fail "$check" "exit status $run_rc"
  elif [ "$(grep -c "MPC initialized on the $modulus" "$D/log-$modulus.txt")" -ne 3 ]; then
    fail "$check" "the parties did not all run on the $modulus: $(grep -m1 'MPC initialized' "$D/log-$modulus.txt")"
  else
    ok "$check" "product, comparison, != and division right at every compute party, on the $modulus"
  fi
done

# debug
D=$WORK/debug
mkdir -p "$D"
(cd "$D" && run_timeout "$TIMEOUT" env CODON_DEBUG=0 "$SEQURE" build "$REPO/scripts/smoke_debug.codon" -o "$D/debug" \
  > build.txt 2>&1 < /dev/null)
rc=$?
if [ $rc -ne 0 ] || [ ! -x "$D/debug" ]; then
  tail -10 "$D/build.txt" | sed 's/^/      /'
  fail debug "the check did not build (exit status $rc)"
else
  (cd "$D" && run_timeout "$TIMEOUT" env -u SEQURE_DEBUG -u SEQURE_DEBUG_STRICT -u SEQURE_DEBUG_VERBOSE \
    -u SEQURE_DEBUG_TOLERANCE -u SEQURE_DEBUG_HE_TOLERANCE SEQURE_CP_COUNT=3 "$D/debug" --local --skip-mhe-setup \
    > log.txt 2>&1 < /dev/null)
  rc=$?
  if [ $rc -ne 0 ] || [ "$(grep -c 'debug: ok 5 checks, 1 mismatch, 1 unchecked' "$D/log.txt")" -ne 2 ]; then
    grep -E 'debug: |\[debug\]' "$D/log.txt" | head -20 | sed 's/^/      /'
    [ -s "$D/log.txt" ] && ! grep -q 'debug: ' "$D/log.txt" && tail -10 "$D/log.txt" | sed 's/^/      /'
    fail debug "exit status $rc; the @debug checks did not report what the check plants"
  else
    ok debug "the @debug checks pass, find the planted bug and report the statement without a plaintext version"
  fi
fi

# arithmetic
D=$WORK/arithmetic
mkdir -p "$D"
(cd "$D" && run_timeout "$TIMEOUT" env CODON_DEBUG=0 "$SEQURE" build -release "$REPO/scripts/smoke_arithmetic.codon" \
  -o "$D/arith" > build.txt 2>&1 < /dev/null)
rc=$?
if [ $rc -ne 0 ] || [ ! -x "$D/arith" ]; then
  tail -10 "$D/build.txt" | sed 's/^/      /'
  fail arithmetic "the check did not build (exit status $rc)"
else
  (cd "$D" && run_timeout "$TIMEOUT" "$D/arith" > log.txt 2>&1 < /dev/null)
  rc=$?
  summary=$(grep '^arithmetic: ' "$D/log.txt" | tail -1)
  if [ $rc -ne 0 ] || [ -z "$summary" ]; then
    if [ -n "$summary" ]; then
      grep '^FAIL' "$D/log.txt" | head -20 | sed 's/^/      /'
    else
      tail -10 "$D/log.txt" | sed 's/^/      /'
    fi
    fail arithmetic "exit status $rc${summary:+; ${summary#arithmetic: }}"
  else
    ok arithmetic "${summary#arithmetic: }"
  fi
fi

# binary-3, binary-4
if [ -n "$BIN" ]; then
  for n in 3 4; do
    D=$WORK/binary-$n
    mkdir -p "$D"
    (cd "$D" && run_timeout "$TIMEOUT" env -i HOME="$HOME" PATH=/usr/bin:/bin SEQURE_CP_COUNT=$n \
      "$BIN" --local > log.txt 2>&1 < /dev/null)
    rc=$?
    if [ $rc -ne 0 ] || ! check_results "$D/log.txt" $n; then
      tail -20 "$D/log.txt" | sed 's/^/      /'
      fail binary-$n "exit status $rc"
    elif [ -n "$(run_sockets "$D")" ]; then
      fail binary-$n "socket files left: $(run_sockets "$D")"
    else
      ok binary-$n "clean environment, MHE setup, results from every compute party"
    fi
  done
fi

# shim
if [ "$PLATFORM" = "linux-x86_64" ]; then
  D=$WORK/shim
  mkdir -p "$D"
  cat > "$D/shim.codon" << 'EOF'
import internal.gc as gc

N = 256
SIZE = 100
blocks = [Ptr[byte](gc.alloc(SIZE)) for _ in range(N)]
for b in blocks:
    for j in range(SIZE):
        b[j] = byte(0xAB)
for i in range(0, N, 4):
    blocks[i] = Ptr[byte](gc.realloc(blocks[i].as_byte(), 10, SIZE))  # shrink below the alignment
for i in range(2, N, 4):
    gc.free(blocks[i].as_byte())
extra = [Ptr[byte](gc.alloc(SIZE)) for _ in range(2 * N)]
for e in extra:
    for j in range(SIZE):
        e[j] = byte(0x11)
damaged = 0
for i in range(1, N, 2):
    for j in range(SIZE):
        if blocks[i][j] != byte(0xAB):
            damaged += 1
            break
print("damaged:", damaged)
EOF
  (cd "$D" && run_timeout "$TIMEOUT" env CODON_DEBUG=0 "$SEQURE" build -release shim.codon -o shim > build.txt 2>&1 \
    < /dev/null)
  # Preloaded as well as linked: the check is about the shim, whichever way a binary gets it
  out=$(cd "$D" && env -i PATH=/usr/bin:/bin LD_PRELOAD="$PREFIX/lib/sequre_align64.so" ./shim 2>&1)
  if [ "$out" = "damaged: 0" ]; then
    ok shim "no neighbour damaged by shrinks and frees"
  else
    fail shim "${out:-the program did not build or run: $(tail -3 "$D/build.txt")}"
  fi
fi

# installer-*
if [ -n "$ARCHIVE" ]; then
  # A stand-in for Codon's archive (the checks are about the installer, not Codon), an archive whose launcher does not
  # run, and a scratch existing install the failing runs must leave alone
  mkdir -p "$WORK/fake/codon-fake/bin" "$WORK/fake/bad"
  printf '#!/bin/sh\n' > "$WORK/fake/codon-fake/bin/codon"
  chmod +x "$WORK/fake/codon-fake/bin/codon"
  FAKE_CODON=$WORK/fake/codon.tar.gz
  tar -czf "$FAKE_CODON" -C "$WORK/fake" codon-fake
  echo "<html><body>Not Found</body></html>" > "$WORK/fake/broken.tar.gz"
  tar -xzf "$ARCHIVE" -C "$WORK/fake/bad"
  printf '#!/bin/sh\nexit 1\n' > "$WORK/fake/bad/bin/sequre"
  tar -czf "$WORK/fake/bad-launcher.tar.gz" -C "$WORK/fake/bad" .
  MISSING_URL=https://github.com/0xTCG/sequre/releases/download/v0.0.0/sequre-smoke-test-missing.tar.gz
  EXISTING=$WORK/existing
  mkdir -p "$EXISTING/bin" "$EXISTING/lib/codon/plugins/sequre"
  cp "$SEQURE" "$EXISTING/bin/sequre"
  printf '#!/bin/sh\n# the existing install'"'"'s codon\n' > "$EXISTING/bin/codon"
  echo "existing" > "$EXISTING/lib/codon/plugins/sequre/plugin.toml"
  BEFORE=$(snapshot "$EXISTING")

  # Detaches a command from the controlling terminal, so that the installer finds none to ask on. A process group
  # leader (run_timeout's job) cannot start a session: setsid forks first, and so does the perl fallback (macOS).
  detach=()
  if command -v setsid > /dev/null 2>&1; then
    detach=(setsid -w)
  elif command -v perl > /dev/null 2>&1; then
    detach=(perl -MPOSIX -e 'my $p = fork() // die "fork: $!"; if ($p) { waitpid($p, 0); exit($? & 127 ? 1 : $? >> 8) }
      POSIX::setsid() or die "setsid: $!"; exec @ARGV or die "exec: $!"')
  fi

  # installer_fails <check> <sequre archive>: the installer stops, says so, and leaves the existing install as it was
  installer_fails() {
    local check=$1 src=$2 h=$WORK/$1 after
    mkdir -p "$h"
    run_timeout "$TIMEOUT" env HOME="$h" SEQURE_INSTALL_DIR="$EXISTING" SEQURE_CODON_ARCHIVE="$FAKE_CODON" \
      SEQURE_ARCHIVE="$src" SEQURE_UPDATE_PATH=no bash "$INSTALL_SH" > "$h/log.txt" 2>&1 < /dev/null
    rc=$?
    after=$(snapshot "$EXISTING")
    if [ $rc -eq 0 ]; then
      fail "$check" "exit status 0"
    elif [ "$after" != "$BEFORE" ]; then
      fail "$check" "the existing install changed"
      diff <(echo "$BEFORE") <(echo "$after") | head -6 | sed 's/^/      /'
    elif ! grep -q -i 'error' "$h/log.txt"; then
      fail "$check" "no error message"
    else
      ok "$check" "exit status $rc, existing install unchanged: $(grep -m1 '^error' "$h/log.txt" | cut -c1-150)"
    fi
  }
  installer_fails installer-404 "$MISSING_URL"
  installer_fails installer-broken "$WORK/fake/broken.tar.gz"
  installer_fails installer-bad-launcher "$WORK/fake/bad-launcher.tar.gz"

  # installer-no-tty: the script on stdin (curl | bash), detached from any terminal
  h=$WORK/installer-no-tty
  mkdir -p "$h"
  echo "# profile" > "$h/.bashrc"
  cat "$INSTALL_SH" | run_timeout "$TIMEOUT" env HOME="$h" SEQURE_INSTALL_DIR="$h/prefix" \
    SEQURE_CODON_ARCHIVE="$FAKE_CODON" SEQURE_ARCHIVE="$ARCHIVE" ${detach[@]+"${detach[@]}"} bash > "$h/log.txt" 2>&1
  rc=$?
  if [ $rc -ne 0 ] || [ ! -x "$h/prefix/bin/sequre" ]; then
    tail -5 "$h/log.txt" | sed 's/^/      /'
    fail installer-no-tty "exit status $rc$([ -x "$h/prefix/bin/sequre" ] || echo ', nothing installed')$([ -s "$h/log.txt" ] || echo ', no output')"
  elif [ "$(cat "$h/.bashrc")" != "# profile" ]; then
    fail installer-no-tty ".bashrc changed without being asked"
  elif ! grep -q 'No terminal to ask on' "$h/log.txt"; then
    fail installer-no-tty "no message about the skipped PATH update"
  else
    ok installer-no-tty "installed, profile untouched, PATH update skipped with a message"
  fi

  # installer-update-path: SEQURE_UPDATE_PATH=yes answers the question
  h=$WORK/installer-update-path
  mkdir -p "$h"
  echo "# profile" > "$h/.bashrc"
  run_timeout "$TIMEOUT" env HOME="$h" SEQURE_INSTALL_DIR="$h/prefix" SEQURE_CODON_ARCHIVE="$FAKE_CODON" \
    SEQURE_ARCHIVE="$ARCHIVE" SEQURE_UPDATE_PATH=yes bash "$INSTALL_SH" > "$h/log.txt" 2>&1 < /dev/null
  rc=$?
  lines=$(grep -c -F "export PATH=$h/prefix/bin:\$PATH" "$h/.bashrc")
  if [ $rc -eq 0 ] && [ "$lines" -eq 1 ]; then
    ok installer-update-path "one PATH line added"
  else
    fail installer-update-path "exit status $rc, $lines PATH lines in .bashrc"
  fi

  # installer-upgrade: over an install of an earlier release (a Sequre plugin without codon-version, with the seq
  # plugin it bundled, a stale stdlib file and header, and a file of the user's in the plugin directory)
  h=$WORK/installer-upgrade
  mkdir -p "$h/prefix/lib/codon/stdlib" "$h/prefix/include/codon" "$h/prefix/lib/codon/plugins/seq" \
    "$h/prefix/lib/codon/plugins/sequre/user-backup"
  echo "stale" > "$h/prefix/lib/codon/stdlib/stale.codon"
  echo "stale" > "$h/prefix/include/codon/stale.h"
  echo 'version = "0.11.3"' > "$h/prefix/lib/codon/plugins/seq/plugin.toml"
  echo "earlier" > "$h/prefix/lib/codon/plugins/sequre/plugin.toml"
  echo "the user's" > "$h/prefix/lib/codon/plugins/sequre/user-backup/kept.txt"
  run_timeout "$TIMEOUT" env HOME="$h" SEQURE_INSTALL_DIR="$h/prefix" SEQURE_CODON_ARCHIVE="$FAKE_CODON" \
    SEQURE_ARCHIVE="$ARCHIVE" SEQURE_UPDATE_PATH=no bash "$INSTALL_SH" > "$h/log.txt" 2>&1 < /dev/null
  rc=$?
  P=$h/prefix/lib/codon/plugins
  problems=""
  [ $rc -eq 0 ] || problems="$problems exit status $rc;"
  [ ! -e "$h/prefix/lib/codon/stdlib/stale.codon" ] || problems="$problems the stale stdlib file stayed;"
  [ ! -e "$h/prefix/include/codon/stale.h" ] || problems="$problems the stale header stayed;"
  [ ! -e "$P/seq" ] || problems="$problems the earlier seq plugin stayed;"
  [ -f "$P/sequre/codon-version" ] || problems="$problems no new plugin;"
  [ -f "$P/sequre.previous/user-backup/kept.txt" ] || problems="$problems the user's file is gone;"
  grep -q 'Moved the earlier Sequre plugin' "$h/log.txt" || problems="$problems no message about the moved plugin;"
  if [ -z "$problems" ]; then
    ok installer-upgrade "stdlib, headers and plugin replaced, bundled seq removed, user's file in sequre.previous"
  else
    tail -5 "$h/log.txt" | sed 's/^/      /'
    fail installer-upgrade "${problems% ;}"
  fi

  # installer-upgrade-lib: over an install of an earlier release whose plugin directory holds a lib/ of shared
  # libraries (which earlier releases bundled there) and nothing else this archive lacks, the plugin is replaced, not
  # moved aside; with a file of another kind in that lib/, it is moved aside (only for an archive without that lib/)
  if [ -d "$WORK/fake/bad/lib/codon/plugins/sequre/lib" ]; then
    ok installer-upgrade-lib "not applicable: the archive has its own lib/codon/plugins/sequre/lib"
  else
    problems=""
    failed_logs=""
    for kind in libraries mixed; do
      h=$WORK/installer-upgrade-$kind
      before=$problems
      mkdir -p "$h/prefix/lib/codon/plugins/sequre/lib"
      echo "earlier" > "$h/prefix/lib/codon/plugins/sequre/plugin.toml"
      echo "earlier" > "$h/prefix/lib/codon/plugins/sequre/lib/libbundled.so"
      echo "earlier" > "$h/prefix/lib/codon/plugins/sequre/lib/libbundled.so.10"
      echo "earlier" > "$h/prefix/lib/codon/plugins/sequre/lib/libbundled.dylib"
      [ $kind = mixed ] && echo "the user's" > "$h/prefix/lib/codon/plugins/sequre/lib/notes.txt"
      run_timeout "$TIMEOUT" env HOME="$h" SEQURE_INSTALL_DIR="$h/prefix" SEQURE_CODON_ARCHIVE="$FAKE_CODON" \
        SEQURE_ARCHIVE="$ARCHIVE" SEQURE_UPDATE_PATH=no bash "$INSTALL_SH" > "$h/log.txt" 2>&1 < /dev/null
      rc=$?
      P=$h/prefix/lib/codon/plugins
      [ $rc -eq 0 ] || problems="$problems $kind: exit status $rc;"
      [ -f "$P/sequre/codon-version" ] || problems="$problems $kind: no new plugin;"
      if [ $kind = libraries ]; then
        [ ! -e "$P/sequre.previous" ] || problems="$problems libraries: the plugin was moved aside;"
        [ ! -e "$P/sequre/lib" ] || problems="$problems libraries: the earlier lib/ stayed;"
        grep -q 'Replacing the Sequre plugin' "$h/log.txt" || problems="$problems libraries: no message about the replaced plugin;"
      else
        [ -f "$P/sequre.previous/lib/notes.txt" ] || problems="$problems mixed: the user's file is gone;"
        grep -q 'Moved the earlier Sequre plugin' "$h/log.txt" || problems="$problems mixed: no message about the moved plugin;"
      fi
      [ "$problems" = "$before" ] || failed_logs="$failed_logs $h/log.txt"
    done
    if [ -z "$problems" ]; then
      ok installer-upgrade-lib "an earlier lib/ of shared libraries replaced with the plugin; with another file in it, moved aside"
    else
      for l in $failed_logs; do tail -5 "$l" | sed 's/^/      /'; done
      fail installer-upgrade-lib "${problems% ;}"
    fi
  fi

  # installer-symlink: an install whose lib/codon is a symbolic link stops before anything is downloaded
  h=$WORK/installer-symlink
  mkdir -p "$h/target/stdlib" "$h/prefix/lib"
  echo "kept" > "$h/target/stdlib/kept.codon"
  ln -s "$h/target" "$h/prefix/lib/codon"
  run_timeout "$TIMEOUT" env HOME="$h" SEQURE_INSTALL_DIR="$h/prefix" SEQURE_CODON_ARCHIVE="$FAKE_CODON" \
    SEQURE_ARCHIVE="$ARCHIVE" SEQURE_UPDATE_PATH=no bash "$INSTALL_SH" > "$h/log.txt" 2>&1 < /dev/null
  rc=$?
  if [ $rc -ne 0 ] && [ -L "$h/prefix/lib/codon" ] && [ -f "$h/target/stdlib/kept.codon" ] &&
     grep -q 'Nothing was installed' "$h/log.txt"; then
    ok installer-symlink "exit status $rc, the link and its target untouched"
  else
    tail -5 "$h/log.txt" | sed 's/^/      /'
    fail installer-symlink "exit status $rc$([ -f "$h/target/stdlib/kept.codon" ] || echo ', target lost files')"
  fi
fi

if [ "$FAILED" -gt 0 ]; then
  echo "$FAILED check(s) failed"
  exit 1
fi
echo "all checks passed"
