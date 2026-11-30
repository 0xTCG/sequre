#include "sequre.h"
#include "expr.h"
#include "obsolete/mpc.h"
#include "mhe.h"
#include "debugger.h"

namespace sequre {

namespace {

// Registers pass in pm once. Codon compares plugin paths as strings and loads a plugin again for another spelling of
// the same directory (--plugin=sequre, then its own path at `import sequre`), calling addIRPasses again: registering
// again gave each pass a second key, and every pass ran twice (M-TOOL-32).
void registerOnce( codon::ir::transform::PassManager *pm, std::unique_ptr<codon::ir::transform::Pass> pass,
                   const std::string &insertBefore ) {
  if ( !pm->hasPass(pass->getKey()) ) pm->registerPass(std::move(pass), insertBefore);
}

} // namespace

void Sequre::addIRPasses( codon::ir::transform::PassManager *pm, bool debug ) {
  // NOTE: ExpressivenessTransformations (and the MHEOptimizations pass chained
  // after it below) realize brand-new function subtrees when they rewrite secure
  // operators (e.g. `ndarray @ Ciphertensor` -> `secure_matmul(mpc, ...)`). Those
  // subtrees can contain `@par` loops (CKKS/ring code). Such loops must be lowered
  // by `core-parallel-openmp`, otherwise the LLVM visitor aborts with
  // "parallel for-loop not lowered". We must therefore run BEFORE that pass in
  // every pipeline. The old placement was buggy in both modes: debug/JIT has no
  // folding pass groups so "" appended at the end (after openmp), and in release
  // `core-folding-pass-group:2` is itself a folding group that runs after openmp
  // lowering -- so both left freshly realized `@par` loops unlowered.
  // `core-parallel-openmp` is present in every pipeline, so anchor to it.
  registerOnce(pm, std::make_unique<ExpressivenessTransformations>(), "core-parallel-openmp");
  registerOnce(pm, std::make_unique<MHEOptimizations>(), "sequre-expressiveness-transformation");
  // The debugger goes before the two passes above, so that it follows the statements of @debug functions before
  // they are rewritten. It goes behind Codon's rewrites of source patterns (enumerate), which expect the loops as the
  // front end made them, and behind Codon's lowering passes; the plaintext versions of callees that the debugger is
  // the first to realize miss those, so it runs them once more itself (debugger.cpp). In a release build it also goes
  // behind NumPy inlining and fusion (fusion crashed on instrumented functions, in its forwarding analysis and
  // depending on where things lie in memory) and before the inlining of generators into loops (it must not follow
  // library code); in a debug build, which has none of these, just before the two passes above.
  std::string before = "sequre-mhe-opt";
  for ( const auto *key : {"core-pythonic-generator-loop-fusion", "core-numpy-lifetime", "core-numpy-bounds-check-elision"} )
    if ( pm->hasPass(key) ) {
      before = key;
      break;
    }
  registerOnce(pm, std::make_unique<Debugger>(), before);
}

} // namespace sequre

extern "C" std::unique_ptr<codon::DSL> load() { return std::make_unique<sequre::Sequre>(); }
