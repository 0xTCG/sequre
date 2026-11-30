#include "expr.h"
#include "helpers/utils.h"
#include "codon/cir/util/cloning.h"
#include "codon/cir/util/irtools.h"
#include "codon/cir/util/matching.h"
#include "codon/cir/transform/lowering/async_for.h"
#include "codon/cir/transform/lowering/await.h"
#include "codon/cir/transform/lowering/imperative.h"
#include "codon/cir/transform/lowering/pipeline.h"
#include "codon/cir/transform/lowering/return.h"
#include "codon/cir/transform/lowering/throw.h"


namespace sequre {

using namespace codon::ir;

void ExpressivenessTransformations::enableSecurity( CallInstr *v ) {
  auto *pf = getParentFunc();
  if ( !hasSequreAttr(pf) ) return;
  
  auto *f = util::getFunc(v->getCallee());
  if ( !f ) return;
  
  bool isEq      = f->getUnmangledName() == Module::EQ_MAGIC_NAME;
  bool isNe      = f->getUnmangledName() == Module::NE_MAGIC_NAME;
  bool isGt      = f->getUnmangledName() == Module::GT_MAGIC_NAME;
  bool isLt      = f->getUnmangledName() == Module::LT_MAGIC_NAME;
  bool isAdd     = f->getUnmangledName() == Module::ADD_MAGIC_NAME;
  bool isSub     = f->getUnmangledName() == Module::SUB_MAGIC_NAME;
  bool isMul     = f->getUnmangledName() == Module::MUL_MAGIC_NAME;
  bool isMatMul  = f->getUnmangledName() == Module::MATMUL_MAGIC_NAME;
  bool isDiv     = f->getUnmangledName() == Module::TRUE_DIV_MAGIC_NAME;
  bool isPow     = f->getUnmangledName() == Module::POW_MAGIC_NAME;
  bool isGetItem = f->getUnmangledName() == Module::GETITEM_MAGIC_NAME;
  bool isSetItem = f->getUnmangledName() == Module::SETITEM_MAGIC_NAME;
  
  if ( !isEq &&
       !isNe &&
       !isGt &&
       !isLt && 
       !isAdd && 
       !isSub && 
       !isMul && 
       !isMatMul && 
       !isPow && 
       !isDiv &&
       !isGetItem &&
       !isSetItem )
    return;

  auto *M        = v->getModule();
  auto *mpc      = pf->arg_begin() == pf->arg_end() ? nullptr : M->Nr<VarValue>(pf->arg_front());
  if ( !mpc || !isMPC(mpc) )
    compilationErrorAt(pf->getSrcInfo(), pf->getUnmangledName() + ": the first argument of a @sequre function must be the MPC instance (sequre.mpc.env.MPCEnv)");
  
  auto typedArgs = getTypedArgs(v);
  auto args      = typedArgs.first;
  auto types     = typedArgs.second;

  bool isVoid    = isSetItem;
  auto *nodeType = isVoid ? types.front() : v->getType();
  
  bool isSqrtInv = false;
  if ( isDiv ) { // Special case where something / sqrt(x) is called
    auto *sqrtInstr = cast<CallInstr>(args.back());
    if ( sqrtInstr ) {
      auto *sqrtFunc = util::getFunc(sqrtInstr->getCallee());
      if ( sqrtFunc )
        isSqrtInv = sqrtFunc->getUnmangledName() == "sqrt";
    }
  }

  if ( !isSecureContainer(nodeType) ) return;
  if ( isMP(nodeType) && !isSqrtInv ) return;
  if ( isSharetensor(nodeType) ) {
    bool lhsIsInt = types.front()->is(M->getIntType());
    bool rhsIsInt = types.back()->is(M->getIntType());

    if ( isGetItem || isSetItem ) return;
    if ( isMul && lhsIsInt ) return;
    if ( isMul && rhsIsInt ) return;
    if ( isPow && lhsIsInt ) return;
    if ( isPow && !rhsIsInt ) return;
  }

  std::string methodName = isEq        ? "secure_eq"
                           : isNe      ? "secure_ne"
                           : isGt      ? "secure_gt"
                           : isLt      ? "secure_lt"
                           : isAdd     ? "secure_add"
                           : isSub     ? "secure_sub"
                           : isMul     ? "secure_mul"
                           : isMatMul  ? "secure_matmul"
                           : isSqrtInv ? "secure_sqrt_inv"
                           : isDiv     ? "secure_div"
                           : isPow     ? "secure_pow"
                           : isGetItem ? "secure_getitem"
                           : isSetItem ? "secure_setitem"
                                       : "invalid_operation";
  if ( looking ) {
    if ( !rewrites ) rewrites = pf;
    return;
  }

  if ( isSqrtInv ) {
    args.back() = cast<CallInstr>(args.back())->back();
    types.back() = args.back()->getType();
  }

  args.insert(args.begin(), mpc);
  types.insert(types.begin(), mpc->getType());

  if ( hasEncOptAttr(pf) && isMatMul ) {
    auto *bpf    = cast<BodiedFunc>(pf);
    auto *series = cast<SeriesFlow>(bpf->getBody());
    auto *assign = cast<AssignInstr>(*series->begin());
    assert ( assign && "Internal error: Method has mhe_enc_opt decorator but static binary expression tree instantiation was not done or failed." );
    
    auto *treeVar = assign->getLhs();
    auto *tree    = M->Nr<VarValue>(treeVar);
    
    assert( args.size() == 3 && "Internal error: Matrix multiplication has more than two arguments" );

    auto *firstArg    = args[1];
    auto *secondArg   = args[2];
    auto  firstArgId  = M->getInt(firstArg->getId());
    auto  secondArgId = M->getInt(secondArg->getId());

    auto *betMatmulHelper = getOrRealizeSequreOptimizationHelper(
      M, "bet_enc_matmul",
      {mpc->getType(), firstArg->getType(), secondArg->getType(),
       tree->getType(), firstArgId->getType(), secondArgId->getType()}, {});
    if ( !betMatmulHelper ) missingOptimizationHelper(pf, "mhe_enc_opt", "bet_enc_matmul");

    auto *betMatmulCall = util::call(
      betMatmulHelper,
      {mpc, firstArg, secondArg, tree, firstArgId, secondArgId});
    assert(betMatmulCall);

    v->replaceAll(betMatmulCall);
    return;
  }

  auto *method = getOrRealizeSequreInternalMethod(M, methodName, types, {});
  if ( !method ) {
    std::cout << "Called at " << v->getSrcInfo() << std::endl;
    std::cout << "within " << pf->getName() << std::endl;
    assert(false && "Aborting due to unsuccessful method realization ...");
  }

  auto *func = util::call(method, args);
  v->replaceAll(func);
}

void ExpressivenessTransformations::handle( CallInstr *v ) { enableSecurity(v); }

void ExpressivenessTransformations::run( Module *M ) {
  // The rewrites call methods of sequre.types.internal, which the package sequre loads but a program that takes
  // Sequre's attribute from sequre.attributes may not (M-IR-15: the compiler segfaulted). It is loaded before the
  // rewrites, outside the walk over the module, and only where some call needs it.
  if ( !getSequreInternalType(M) ) loadSequreInternal(M);
  OperatorPass::run(M);
}

void ExpressivenessTransformations::loadSequreInternal( Module *M ) {
  looking = true;
  rewrites = nullptr;
  OperatorPass::run(M);
  looking = false;
  if ( !rewrites ) return;

  auto failure = importOnDemand(M, "sequre.types.internal");
  if ( !failure.empty() )
    compilationErrorAt(rewrites->getSrcInfo(),
                       rewrites->getUnmangledName() + ": Sequre rewrites the secure operators of @sequre functions into calls of sequre.types.internal, which this program does not load, and importing it failed:" + failure);
  if ( !getSequreInternalType(M) )
    compilationErrorAt(rewrites->getSrcInfo(),
                       rewrites->getUnmangledName() + ": Sequre rewrites the secure operators of @sequre functions into calls of sequre.types.internal, which this program does not load and the compiler could not import: take the attribute from the package (from sequre import sequre)");

  // Codon's lowering passes ran before this one (ir/sequre.cpp), and the code the import brought in needs them as the
  // package's does (a bare `raise`, a function that may end without a return); the debugger runs them again for the
  // same reason (ir/debugger.cpp). They leave what is lowered already as it is.
  codon::ir::transform::lowering::PipelineLowering().run(M);
  codon::ir::transform::lowering::ImperativeForFlowLowering().run(M);
  codon::ir::transform::lowering::MissingReturnLowering().run(M);
  codon::ir::transform::lowering::ThrowLowering().run(M);
  codon::ir::transform::lowering::AsyncForLowering().run(M);
  codon::ir::transform::lowering::AwaitLowering().run(M);
}

} // namespace sequre
