#include <array>
#include <functional>
#include <unordered_map>
#include <unordered_set>

#include "codon/cir/util/irtools.h"
#include "codon/parser/ast/error.h"
#include "codon/parser/cache.h"
#include "codon/parser/common.h"
#include "utils.h"

namespace sequre {

using namespace codon::ir;

const std::string ckksPlaintextTypeSuffix = ".lattiseq.ckks.Ciphertext";
const std::string ckksCiphertextTypeSuffix = ".lattiseq.ckks.Plaintext";
const std::string sharetensorTypeSuffix = ".types.sharetensor.Sharetensor";
const std::string cipherTensorTypeSuffix = ".types.ciphertensor.Ciphertensor";
const std::string MPPTypeSuffix = ".types.multiparty_partition.MPP";
const std::string MPATypeSuffix = ".types.multiparty_aggregate.MPA";
const std::string MPUTypeSuffix = ".types.multiparty_union.MPU";

// Codon 0.19.6 names a plugin-provided module after the *first* registered
// search root that prefixes its file (codon/parser/common.cpp:get_root).
// The generic "<codon>/lib/codon/plugins" root (registered unconditionally
// for plugin auto-discovery) is an ancestor of the Sequre plugin's own
// stdlib root ("<codon>/lib/codon/plugins/sequre/stdlib", registered only
// once the plugin is loaded) and is checked first, so Sequre's modules are
// actually named "std.sequre.stdlib.sequre.*", not "std.sequre.*". Each
// lookup below tries both forms so this is robust to either resolution
// order without depending on codon-internal search-path precedence.
static constexpr std::array<const char *, 2> sequreAttributeModules = {
  "std.sequre.attributes",
  "std.sequre.stdlib.sequre.attributes",
};

static constexpr std::array<const char *, 2> sequreRuntimeModules = {
  "std.sequre.runtime",
  "std.sequre.stdlib.sequre.runtime",
};

static constexpr std::array<const char *, 2> sequreMpcEnvModules = {
  "std.sequre.mpc.env",
  "std.sequre.stdlib.sequre.mpc.env",
};

static constexpr std::array<const char *, 2> sequreInternalModules = {
  "std.sequre.types.internal",
  "std.sequre.stdlib.sequre.types.internal",
};

static constexpr std::array<const char *, 2> sequreOptimizationModules = {
  "std.optimization.ir.__init__",
  "std.sequre.stdlib.optimization.ir.__init__",
};

static bool hasTypeSuffix(Type *t, const std::string &suffix) {
  if (!t) return false;
  // Only match against the type's own base name, not nested generic
  // arguments (e.g. List[Ciphertensor[Ciphertext]] must not match
  // Ciphertensor, even though the substring appears nested inside it).
  std::string name = t->getName();
  auto bracketPos = name.find('[');
  std::string base = bracketPos == std::string::npos ? name : name.substr(0, bracketPos);
  return base.find(suffix) != std::string::npos;
}

static bool hasAttributeInAnyModule(Func *f, const std::array<const char *, 2> &modules,
                                    const char *name) {
  if (!f)
    return false;

  for (const auto *module : modules) {
    if (util::hasAttribute(f, codon::ast::getMangledFunc(module, name)))
      return true;
  }

  return false;
}

static Type *getOrRealizeAnyType(Module *M, const std::array<const char *, 2> &modules,
                                 const char *name,
                                 const std::vector<Generic> &generics) {
  for (const auto *module : modules) {
    if (auto *type = M->getOrRealizeType(codon::ast::getMangledClass(module, name), generics))
      return type;
  }

  return nullptr;
}


std::pair<std::vector<Value *>, std::vector<Type *>> getTypedArgs( CallInstr *v, int skip) {
    std::vector<Value *> args;
    std::vector<Type *> types;

    int idx = 0;
    for ( auto it = v->begin(); it != v->end(); ++it, ++idx ) {
      if ( idx < skip )
        continue;

      auto *arg = *it;
      args.push_back(arg);
      types.push_back(arg->getType());
    }

    return std::make_pair(args, types);
}

bool isUnaryInstr(CallInstr *instr) {
    return instr->numArgs() == 1;
}

bool isBinaryInstr(CallInstr *instr) {
    return instr->numArgs() == 2;
}

bool hasSequreAttr( Func *f ) {
  return hasAttributeInAnyModule(f, sequreAttributeModules, "sequre") ||
         hasAttributeInAnyModule(f, sequreRuntimeModules, "local") ||
         hasAttributeInAnyModule(f, sequreRuntimeModules, "online") ||
         hasAttributeInAnyModule(f, sequreRuntimeModules, "main");
}

bool hasPolyOptAttr( Func *f ) {
  return hasAttributeInAnyModule(f, sequreAttributeModules, "mpc_poly_opt");
}

bool hasMatmulReorderOptAttr( Func *f ) {
  return hasAttributeInAnyModule(f, sequreAttributeModules, "reorder_matmul");
}

bool hasCipherOptAttr( Func *f ) {
  return hasAttributeInAnyModule(f, sequreAttributeModules, "mhe_cipher_opt");
}

bool hasEncOptAttr( Func *f ) {
  return hasAttributeInAnyModule(f, sequreAttributeModules, "mhe_enc_opt");
}

bool hasMatOptAttr( Func *f ) {
  return hasAttributeInAnyModule(f, sequreAttributeModules, "mhe_mat_opt");
}

bool hasDebugAttr( Func *f ) {
  return hasAttributeInAnyModule(f, sequreAttributeModules, "debug");
}

bool hasCKKSPlaintext( Type *t ) {
  return hasTypeSuffix(t, ckksPlaintextTypeSuffix);
}

bool hasCKKSCiphertext( Type *t ) {
  return hasTypeSuffix(t, ckksCiphertextTypeSuffix);
}

bool isCKKSPlaintext( Type *t ) {
  return hasTypeSuffix(t, ckksPlaintextTypeSuffix);
}

bool isCKKSCiphertext( Type *t ) {
  return hasTypeSuffix(t, ckksCiphertextTypeSuffix);
}

bool isSharetensor( Type *t ) {
  return hasTypeSuffix(t, sharetensorTypeSuffix);
}

bool isCiphertensor( Type *t ) {
  return hasTypeSuffix(t, cipherTensorTypeSuffix);
}

bool isMPP( Type *t ) {
  return hasTypeSuffix(t, MPPTypeSuffix);
}

bool isMPA( Type *t ) {
  return hasTypeSuffix(t, MPATypeSuffix);
}

bool isMPU( Type *t ) {
  return hasTypeSuffix(t, MPUTypeSuffix);
}

bool isMP( Type *t ) {
  return isMPP(t) || isMPA(t) || isMPU(t);
}

bool isSecureContainer( Type *t ) {
  return isSharetensor(t) || isCiphertensor(t) || isMP(t);
}

// Whether a type's name mentions a secure container anywhere: the type itself, or one it is built from (a list or
// tuple of secure values, a class instantiated with one)
bool hasSecureContainerName( const std::string &name ) {
  for ( const auto *suffix : {&sharetensorTypeSuffix, &cipherTensorTypeSuffix, &MPPTypeSuffix, &MPATypeSuffix,
                              &MPUTypeSuffix} )
    if ( name.find(*suffix) != std::string::npos ) return true;
  return false;
}

// Whether values of type t hold secure data: the type's name mentions a secure container (see above), or one of its
// fields does (a class of the program's own with a secure field, whose name says nothing). The MPC environment is
// not data. settled turns false when a class without fields was looked at: the type checker makes a class's IR type
// before its fields, so such a class may still get a secure field.
static bool holdsSecureContainer( Type *t, std::unordered_set<Type *> &visiting, bool &settled ) {
  if ( !t ) return false;
  if ( hasSecureContainerName(t->getName()) ) return true;
  if ( isMPCEnvType(t) || !visiting.insert(t).second ) return false;   // (a type that contains itself)
  if ( auto *derived = cast<DerivedType>(t) ) return holdsSecureContainer(derived->getBase(), visiting, settled);
  if ( auto *membered = cast<MemberedType>(t) ) {
    if ( membered->begin() == membered->end() ) settled = false;
    for ( auto &field : *membered )
      if ( holdsSecureContainer(field.getType(), visiting, settled) ) return true;
  }
  return false;
}

bool hasSecureContainer( Type *t ) {
  static std::unordered_map<Type *, bool> known;
  auto found = known.find(t);
  if ( found != known.end() ) return found->second;
  std::unordered_set<Type *> visiting;
  bool settled = true;
  bool holds = holdsSecureContainer(t, visiting, settled);
  if ( holds || settled ) known[t] = holds;   // an answer that cannot change
  return holds;
}

// Whether t is the MPC environment's type (MPCEnv[TP]); unlike isMPC, it takes any type
bool isMPCEnvType( Type *t ) {
  if ( !t ) return false;
  std::string name = t->getName();
  auto base = name.substr(0, name.find('['));
  return base.find(".mpc.env.MPCEnv") != std::string::npos;
}

// False also where the program does not load sequre.mpc.env (no value can be an MPCEnv then); the callers stop the
// compilation with an error
bool isMPC( Value *value ) {
  auto generics = value->getType()->getGenerics();
  if ( generics.size() != 1 ) return false;
  auto *M = value->getModule();
  auto *mpcType = getOrRealizeAnyType(M, sequreMpcEnvModules, "MPCEnv", generics);
  return mpcType && value->getType()->is(mpcType);
}

void compilationErrorAt( const codon::SrcInfo &src, const std::string &message ) {
  codon::compilationError(message, src.file.str(), src.line, src.col);
  std::abort();
}

Type *getSequreInternalType( Module *M ) {
  return getOrRealizeAnyType(M, sequreInternalModules, "Internal", {});
}

std::string importOnDemand( Module *M, const std::string &module ) {
  auto *cache = M->getCache();
  std::vector<SeriesFlow *> blocks;
  try {
    blocks = cache->parseCode("import " + module + "\n");
  } catch ( const codon::exc::ParserException &e ) {
    // A module that fails after a class the caller looks for is defined leaves the class behind: the caller must
    // stop on the failure itself
    std::string messages;
    for ( const auto &trace : e.getErrors() )
      for ( const auto &message : trace ) messages += "\n  " + message.toString();
    return messages.empty() ? "\n  " + std::string(e.what()) : messages;
  }

  // Codon puts what initializes the modules the import loads (the blocks) in front of the program's first statement:
  // ahead of the program's own imports, which initialize the modules the new ones import (a module that is loaded
  // already gets no initialization at a later import, so nothing initializes those first). A release build, whose
  // optimizer has removed that statement (`__name__ = "__main__"`) where nothing reads it, gets the blocks at the end
  // of main, after the program has run. They go behind the program's last top-level import instead: a call of a
  // module's import function, or a block an earlier import of this kind put there (it assigns the import variables of
  // the modules it loads, then calls). (A program that runs code before its last top-level import initializes them
  // after that code; one without a top-level import keeps Codon's placement.)
  auto *main = cast<BodiedFunc>(M->getMainFunc());
  auto *body = main ? cast<SeriesFlow>(main->getBody()) : nullptr;
  if ( !body ) return "";
  // A module's import variable and its import function (<variable>_call), named <name>.<n>:<overload> in the IR
  std::unordered_set<std::string> importVariables, importFunctions;
  for ( const auto &entry : cache->imports )
    if ( !entry.second.importVar.empty() ) {
      importVariables.insert(entry.second.importVar);
      importFunctions.insert(entry.second.importVar + "_call");
    }
  auto base = []( const std::string &name ) {
    auto start = name.rfind('.', 0) == 0 ? 1 : 0;
    return name.substr(start, name.find_first_of(".:", start) - start);
  };
  std::function<bool( Value * )> initializes = [&]( Value *v ) -> bool {
    if ( auto *call = cast<CallInstr>(v) ) {
      auto *f = util::getFunc(call->getCallee());
      return f && importFunctions.count(base(f->getName())) > 0;
    }
    auto *series = cast<SeriesFlow>(v);
    if ( !series ) return false;
    bool calls = false;
    for ( auto *statement : *series ) {
      auto *assign = cast<AssignInstr>(statement);
      if ( initializes(statement) )
        calls = true;
      else if ( !assign || !importVariables.count(base(assign->getLhs()->getName())) )
        return false;
    }
    return calls;
  };
  std::set<Value *> moving(blocks.begin(), blocks.end());
  auto anchor = body->end();
  for ( auto it = body->begin(); it != body->end(); ++it )
    if ( !moving.count(*it) && initializes(*it) ) anchor = it;
  if ( anchor == body->end() ) return "";
  auto at = std::next(anchor);
  for ( auto *block : blocks ) {
    auto found = std::find(body->begin(), body->end(), block);
    if ( found == body->end() ) continue;   // not in main's body
    if ( found == at ) {
      ++at;
      continue;
    }
    body->erase(found);
    body->insert(at, block);
  }
  return "";
}

Type *getTupleType( int n, Type *elemType, Module *M ) {
  std::vector<Type *> tupleTypes;
  for (int i = 0; i != n; ++i) tupleTypes.push_back(elemType);
  return M->getTupleType(tupleTypes);
}

Type *getTupleType( std::vector<Value *> vals, Module *M ) {
  std::vector<Type *> tupleTypes;
  for ( auto *v : vals ) tupleTypes.push_back(v->getType());
  return M->getTupleType(tupleTypes);
}

Func *getOrRealizeSequreInternalMethod( Module *M, std::string const &methodName,
                                        std::vector<Type *> args,
                                        std::vector<Generic> generics ) {
  auto *sequreInternalType = getSequreInternalType(M);
  // The expressiveness pass loads the module before it rewrites a call; getOrRealizeMethod does not take a null type
  if ( !sequreInternalType ) return nullptr;
  auto *method = M->getOrRealizeMethod(sequreInternalType, methodName, args, generics);

  if ( !method ) {
    std::cout << "\nSEQURE TYPE REALIZATION ERROR: Could not realize internal method: " << methodName
              << "\n\tfor parameters ";

    for ( auto arg : args )
      std::cout << "\n\t\t" << arg->getName();

    std::cout << std::endl;
  }

  return method;
}

Func *getOrRealizeSequreOptimizationHelper( Module *M, std::string const &funcName,
                                            std::vector<Type *> args,
                                            std::vector<Generic> generics ) {
  Func *func = nullptr;
  for (const auto *module : sequreOptimizationModules) {
    func = M->getOrRealizeFunc(funcName, args, generics, module);
    if (func)
      break;
  }

  if ( !func ) {
    std::cout << "\nSEQURE TYPE REALIZATION ERROR: Could not realize helper func: " << funcName
              << "\n\tfor parameters ";

    for ( auto arg : args )
      std::cout << "\n\t\t" << arg->getName();

    std::cout << std::endl;
  }

  return func;
}

void missingOptimizationHelper( const Func *f, const std::string &attribute, const std::string &helper ) {
  compilationErrorAt(f->getSrcInfo(), f->getUnmangledName() + ": @" + attribute + " needs " + helper + " of optimization.ir, which the program does not load (take the attribute from the package: from sequre import " + attribute + ") or whose types do not fit (see above)");
}

bool isCallOfName( const Value *value, const std::string &name ) {
  if (auto *call = cast<CallInstr>(value)) {
    auto *fn = util::getFunc(call->getCallee());
    if ( !fn || call->numArgs() == 0 || fn->getUnmangledName() != name )
      return false;

    return true;
  }

  return false;
}

Value *findCallByName( Value *value, const std::string &name, std::set<Value *> visited = {} ) {
  if ( visited.count(value) ) return nullptr;
  if ( isCallOfName(value, name) ) return value;

  for ( auto *usedValue : value->getUsedValues() )
    if ( auto *foundCall = findCallByName(usedValue, name, visited) )
      return foundCall;

  return nullptr;
}

void visitAllNodes( Value *value, std::set<Value *> &visited ) {
  visited.insert(value);
  for ( auto *usedValue : value->getUsedValues() ) visitAllNodes(usedValue, visited);
}

std::string const getOperation( CallInstr *callInstr ) {
  auto *callee = callInstr->getCallee();
  assert(callee);

  auto *func = util::getFunc(callee);
  assert(func);

  return func->getUnmangledName();
}

CallInstr *revealCall( Var *var, VarValue *mpc ) {
  assert( isSecureContainer(var->getType()) && "ERROR: Reveal call called on top of non-secure container" );
  auto *varType = var->getType();

  std::string namePath;
  if ( isSharetensor(varType) )
    namePath = sharetensorTypeSuffix;
  else if ( isCiphertensor(varType) )
    namePath = cipherTensorTypeSuffix;
  else if ( isMPP(varType) )
    namePath = MPPTypeSuffix;
  else if ( isMPA(varType) )
    namePath = MPATypeSuffix;
  else if ( isMPU(varType) )
    namePath = MPUTypeSuffix;
  else
    throw "ERROR: Reveal call called on top of non-secure container";

  auto *M          = var->getModule();
  auto *method     = M->getOrRealizeMethod(varType, "reveal", { varType, mpc->getType() }, {});
  if ( !method )
    std::cout << "\nSEQURE TYPE REALIZATION ERROR: Could not realize reveal method for " << varType->getName() << "\n";
  return util::call(method, { M->Nr<VarValue>(var), mpc });
}

} // namespace sequre
