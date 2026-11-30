// The @debug pass.
//
// In a @debug function, every statement that computes a secure value is followed by the same statement on plaintext
// copies of the secure variables (their twins) and by a call that reveals the secure result and compares it with the
// twin's (stdlib/sequre/debugger.codon holds the calls, stdlib/sequre/mpc/debugger.codon their state):
//
//     b = f(mpc, a)          if on:                                   # on = entering(mpc), where the function starts
//                                <a's twin is brought up to date>
//                            pre = before(mpc, on)
//                            b = f(mpc, a)                            # the statement, where and as it was
//                            if begin(mpc, pre, on):                  # the compute parties, while the checks are on
//                                try:    plain = f(mpc, a_twin); ok = True
//                                except: ok = False
//                                b_twin = check(mpc, site, b, plain) if ok else raised(mpc, site, b, error)
//                                end(mpc)
//
// The twin of a call. The IR is typed, so the twin of a call is not a copy of it: the callee is resolved again for
// the twins' types (an operator and a method through Codon's own resolution, any other function by realizing the
// same generic function). A statement whose twin does not type-check has no plaintext version: its twin starts from
// the revealed value, and the report says why.
//
// A twin's type. A twin variable has the type of the plaintext value its first statement gives it, which is the
// type a plaintext run of the function has there (a float where the secure run has a tensor of one element).
// Arguments, values without a plaintext version, and tuples and lists of secure values have the type of a reveal, and
// so do variables that more than one statement gives a value (an assignment in a branch or a loop after another,
// `x += y`): their plaintext values may differ in type from one statement to the next (a mask of booleans, then
// numbers), and the type of a reveal holds them all.
//
// A twin's state. Beside each twin there is a number: -1 while the twin holds nothing the debugger can use (it was
// never assigned, `del` emptied the variable, or a statement the debugger does not follow may have changed its secure
// value), otherwise the value that the function's count of changes (its epoch) had when the twin was last known to
// hold what the secure run holds. The count goes up after every statement that may change a secure value in place (an
// update in place, a call that is given a secure value, a round of a loop over a generator held in a variable): such
// a statement may change other variables too, since secure values share storage (a row of a Sharetensor, an alias).
// Where an exception may have skipped that (in a handler, in a finally block that reads secure values when its try
// body did not run to its end) the twins of the variables the try body mentions go to -1. Before a statement's
// plaintext version reads a twin whose number is not the count's, the twin is brought up to date: in step mode it
// takes what the secure run holds now (stepped), in drift mode it stays as it is; a twin at -1 starts again from the
// secure run in both modes (restarted). A variable that may hold nothing where it is read (first assigned in a branch
// or a loop: Codon reads it as `(undef(v:used, "v"); v)`) is brought up to date only where its flag says it holds a
// value.
//
// Values that enter. Some secure values have no plaintext counterpart to be compared with: their twins start from the
// secure run, and the report calls them inputs. These are the arguments, values that no secure value goes into (an
// encryption, a protocol call on raw shares), secret random draws (the secure types' rand and generate_random_bits,
// also inside a larger statement), the variable of a loop over an iterator, and secure values read from where the
// debugger does not look (a global, a field of an object, an element of a global list), which enter at every use,
// since they may change between two statements.
//
// The statement stays as written: nothing in it is moved or evaluated in another order. A public value that the
// plaintext version must not compute again (a random draw, a call with effects) is kept where the statement
// computes it (`g()` becomes `(kept := g())`, and the plaintext version reads `kept`), and a public object given to
// a callee is copied there (snapshot), so that the callee's plaintext version changes its own copy.
//
// Where it runs (ir/sequre.cpp): behind Codon's lowering passes and its rewrites of source patterns (enumerate), in
// a release build also behind NumPy inlining and fusion, and before Codon inlines generators into loops and before
// Sequre's other passes, so that it follows the statements as written. The functions it realizes (the plaintext
// versions of callees, its own calls) miss the lowering passes that ran before it: it runs them once more at its end.

#include <array>
#include <cctype>
#include <cstdlib>
#include <cxxabi.h>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <typeinfo>
#include <unordered_set>
#include <vector>

#include "debugger.h"
#include "helpers/utils.h"
#include "codon/cir/transform/lowering/async_for.h"
#include "codon/cir/transform/lowering/await.h"
#include "codon/cir/transform/lowering/imperative.h"
#include "codon/cir/transform/lowering/pipeline.h"
#include "codon/cir/transform/lowering/return.h"
#include "codon/cir/transform/lowering/throw.h"
#include "codon/cir/util/cloning.h"
#include "codon/cir/util/format.h"
#include "codon/cir/util/irtools.h"
#include "codon/parser/ast/error.h"
#include "codon/parser/cache.h"
#include "codon/parser/common.h"
#include "codon/parser/visitors/typecheck/ctx.h"
#include "codon/util/common.h"

namespace sequre {

using namespace codon::ir;
namespace ast = codon::ast;

const std::string Debugger::KEY = "sequre-debugger";

namespace {

// Both layouts of the plugin's stdlib (see helpers/utils.cpp)
const std::array<const char *, 2> helperModules = {
  "std.sequre.debugger",
  "std.sequre.stdlib.sequre.debugger",
};
const std::array<const char *, 2> stateModules = {
  "std.sequre.mpc.debugger",
  "std.sequre.stdlib.sequre.mpc.debugger",
};

const std::string WRAPPER_PREFIX = "__sequre_debug_twin_";
const std::string TWIN_OPERATOR_PREFIX = "twin";
// Set on a function once it is instrumented (the plugin, and so the pass, may be loaded twice)
const std::string INSTRUMENTED = "sequre.debug.instrumented";

// Operators that change their first operand in place
const std::set<std::string> inPlaceOperators = {
  "__setitem__", "__delitem__", "__iadd__",  "__isub__", "__imul__", "__itruediv__", "__ifloordiv__", "__imod__",
  "__ipow__",    "__imatmul__", "__iand__",  "__ior__",  "__ixor__", "__ilshift__",  "__irshift__",
};
// Methods of the secure types that leave the values of the tensors they are given as they were
const std::set<std::string> readOnlyMethods = {
  "reveal", "copy", "astype", "sum",  "flatten",  "reshape", "expand_dims", "to_fp",
  "trunc",  "dot",  "zeros",  "ones", "is_empty", "is_fp",   "is_public",
};

// Methods of the secure types that draw secret randomness: what they give has no plaintext equivalent, it enters
const std::set<std::string> drawingMethods = {"rand", "generate_random_bits"};

// For work on the pass itself: SEQURE_DEBUG_PASS_LOG=1 logs, at compile time, each @debug function, the plaintext
// version found for each call and why a statement has none; SEQURE_DEBUG_PASS_DUMP=1 adds the instrumented IR
bool logging() { return std::getenv("SEQURE_DEBUG_PASS_LOG") != nullptr; }

std::string baseName( const std::string &name ) { return name.substr(0, name.find('[')); }

bool endsWith( const std::string &s, const std::string &suffix ) {
  return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool isOperatorName( const std::string &name ) {
  return name.size() > 4 && name.compare(0, 2, "__") == 0 && endsWith(name, "__");
}

bool isTupleType( Type *t ) { return t && baseName(t->getName()) == "Tuple"; }

bool isListType( Type *t ) { return t && endsWith(baseName(t->getName()), ".list.List.0"); }

// The name a variable has in the source ("" for the compiler's own temporaries)
std::string userName( const Var *v ) {
  auto name = v->getName();
  name = name.substr(0, name.find('.'));
  if ( name.empty() || name[0] == '%' ) return "";
  return name;
}

// Codon reads a variable that is not assigned on every path to the read as `(undef(v:used, "v"); v)`: a check that it
// holds a value, then the variable. The variable that v reads, plainly or behind that check (nullptr if v is
// anything else); `assigned` gets the flag the check tests (nullptr for a plain read: the variable holds a value). In
// a release build constant propagation may have put `true` in the flag's place, or folded the check away and left the
// variable alone in the expression: the variable holds a value there.
VarValue *asRead( Value *v, Var **assigned = nullptr ) {
  if ( assigned ) *assigned = nullptr;
  if ( auto *plain = cast<VarValue>(v) ) return plain;
  auto *flow = cast<FlowInstr>(v);
  auto *series = flow ? cast<SeriesFlow>(flow->getFlow()) : nullptr;
  auto *value = flow ? cast<VarValue>(flow->getValue()) : nullptr;
  if ( !series || !value ) return nullptr;
  Var *flag = nullptr;
  bool holds = false;
  int statements = 0;
  for ( auto *s : *series ) {
    auto *call = cast<CallInstr>(s);
    auto *callee = call ? util::getFunc(call->getCallee()) : nullptr;
    if ( ++statements > 1 || !callee || call->numArgs() != 2 || callee->getUnmangledName() != "undef" ) return nullptr;
    if ( auto *tested = cast<VarValue>(call->front()) )
      flag = tested->getVar();
    else if ( auto *known = cast<BoolConst>(call->front()); known && known->getVal() )
      holds = true;
    else
      return nullptr;
  }
  if ( statements > 0 && !flag && !holds ) return nullptr;
  if ( assigned ) *assigned = flag;
  return value;
}

std::string fileName( const std::string &path ) {
  auto slash = path.find_last_of('/');
  return slash == std::string::npos ? path : path.substr(slash + 1);
}

std::string firstLine( const std::string &text ) {
  auto line = text.substr(0, text.find('\n'));
  return line.size() > 160 ? line.substr(0, 157) + "..." : line;
}

template <typename T> void addUnique( std::vector<T *> &list, T *item ) {
  for ( auto *other : list )
    if ( other->getId() == item->getId() ) return;
  list.push_back(item);
}

[[noreturn]] void refuse( const Func *f, const std::string &message ) {
  auto src = f->getSrcInfo();
  codon::compilationError("@debug " + f->getUnmangledName() + ": " + message, src.file.str(), src.line, src.col);
  std::abort();
}

// ---- Speculative realization ------------------------------------------------------------------------------------
// A realization that fails to type-check throws out of Codon's type checker and leaves its contexts half-updated
// (pushed bases and blocks, bindings, half-made realizations). The compiler would exit on such an error; here it only
// means "no plaintext version", so everything is saved first and put back on failure, after the type checker's own
// recipe (TypecheckVisitor::prepareVTables, its `install` step).
struct SavedContext {
  std::shared_ptr<ast::TypeContext> active;
  std::unique_ptr<ast::TypeContext> state;
  std::unique_ptr<ast::TypeContext::BindingCheckpoint> bindings;
};

class Speculation {
  Module *M;
  ast::Cache *cache;

public:
  int attempts = 0, rolledBack = 0;

  explicit Speculation( Module *M ) : M(M), cache(M->getCache()) {}

  // Whether the type checker's contexts see a checkpoint made here. They find it through a registry that this
  // plugin and the compiler must share; if they did not, a failed attempt would put nothing back.
  bool works() {
    for ( const auto &[name, imported] : cache->imports )
      if ( imported.ctx ) {
        bool seen = false;
        {
          ast::TypeContext::BindingCheckpoint probe(imported.ctx.get(), [&seen]() { seen = true; });
          imported.ctx->addBlock();
          imported.ctx->popBlock();
        }
        return seen;
      }
    return false;
  }

  // attempt(): a realized function, or nullptr when nothing matches. why: what stopped it.
  template <typename Attempt> Func *run( Attempt &&attempt, std::string &why ) {
    ++attempts;
    auto oldLevel = codon::getLogger().level;
    auto oldErrors = cache->errors;
    std::vector<SavedContext> contexts;
    contexts.reserve(cache->imports.size());
    std::unordered_set<ast::TypeContext *> seen;
    for ( const auto &[name, imported] : cache->imports )
      if ( imported.ctx && seen.insert(imported.ctx.get()).second ) {
        contexts.push_back({imported.ctx, nullptr, nullptr});
        auto *saved = &contexts.back();
        saved->bindings = std::make_unique<ast::TypeContext::BindingCheckpoint>(imported.ctx.get(), [saved]() {
          saved->state = std::make_unique<ast::TypeContext>(saved->active->saveInferenceState());
        });
      }
    // What is unfinished before the attempt stays so: realizations without IR, and those that wait for their body
    std::set<std::pair<std::string, std::string>> incomplete;
    for ( const auto &[name, function] : cache->functions )
      for ( const auto &[key, realization] : function.realizations )
        if ( !realization->ir ) incomplete.emplace(name, key);
    auto pending = cache->pendingRealizations;
    // The checkpoints unregister in reverse order of registration
    auto release = [&]() {
      for ( auto it = contexts.rbegin(); it != contexts.rend(); ++it ) it->bindings.reset();
    };

    try {
      auto *f = attempt();
      release();
      if ( !f && why.empty() ) why = "it does not take these arguments";
      return f;
    } catch ( const codon::exc::ParserException &e ) {
      ++rolledBack;
      why = e.getErrors().empty() ? std::string("it does not type-check") : firstLine(e.getErrors().getMessage());
      codon::getLogger().level = oldLevel;
      cache->errors = std::move(oldErrors);
      for ( auto &[active, saved, bindings] : contexts )
        if ( saved ) {
          bindings->rollback([]( const auto &item ) { return item->isGlobal(); });
          active->restoreInferenceState(std::move(*saved));
        }
      release();

      // What the attempt leaves behind goes: the realizations it did not finish (no IR), and the ones it finished
      // on the way, which wait for their bodies and may call the unfinished ones. A later realization makes anew
      // what it needs of them.
      std::unordered_set<const void *> dropped;
      std::vector<Func *> orphans;
      for ( auto it = cache->pendingRealizations.begin(); it != cache->pendingRealizations.end(); ) {
        if ( pending.count(*it) ) {
          ++it;
          continue;
        }
        auto function = cache->functions.find(it->first);
        if ( function != cache->functions.end() ) {
          auto realization = function->second.realizations.find(it->second);
          if ( realization != function->second.realizations.end() && realization->second ) {
            if ( dropped.insert(realization->second.get()).second && realization->second->ir )
              orphans.push_back(realization->second->ir);
          }
        }
        it = cache->pendingRealizations.erase(it);
      }
      for ( auto &[name, function] : cache->functions )
        for ( auto it = function.realizations.begin(); it != function.realizations.end(); ) {
          bool unfinished = !it->second->ir && !incomplete.count({name, it->first});
          if ( unfinished || dropped.count(it->second.get()) )
            it = function.realizations.erase(it);
          else
            ++it;
        }
      for ( auto *f : orphans ) M->remove(f);
      return nullptr;
    }
  }
};

// ---- What the pass shares over a module ------------------------------------------------------------------------
struct Shared {
  Module *M;
  ast::Cache *cache;
  Speculation speculation;
  std::map<std::string, std::string> wrappers;          // a method call's shape -> its generated wrapper
  std::map<std::string, Func *> resolved;                // a call's callee and twin types -> the twin's callee
  std::map<std::string, std::string> unresolved;         // ... or why there is none
  std::map<std::string, Func *> helpers;                 // a helper and its argument types -> its realization
  std::map<std::string, std::string> noHelpers;          // ... or why there is none
  std::map<std::pair<Type *, Type *>, Type *> twinTypes; // (mpc's type, a type) -> its twin's type (nullptr: none)
  std::map<Type *, bool> sharable;                       // a type -> whether its values cannot be changed
  int functions = 0;

  explicit Shared( Module *M ) : M(M), cache(M->getCache()), speculation(M) {}

  ast::types::FuncType *findFunction( const std::array<const char *, 2> &modules, const std::string &name ) {
    for ( const auto *module : modules )
      if ( auto *f = cache->findFunction(codon::ast::getMangledFunc(module, name)) ) return f;
    return nullptr;
  }

  // The name an identifier has in the source (Cache::rev stops the compiler on a name it does not know)
  std::string sourceName( const std::string &canonical ) {
    auto found = cache->reverseIdentifierLookup.find(canonical);
    if ( found != cache->reverseIdentifierLookup.end() ) return found->second;
    return canonical.substr(0, canonical.find('.'));
  }

  // Whether every type has a source-level type behind it (the type checker works on those)
  static bool typed( const std::vector<Type *> &types ) {
    for ( auto *t : types )
      if ( !t || !t->getAstType() ) return false;
    return true;
  }

  std::vector<ast::types::TypePtr> astTypes( const std::vector<Type *> &types ) {
    // The return type first: unknown
    std::vector<ast::types::TypePtr> ret = {
      std::make_shared<ast::types::LinkType>(cache, ast::types::LinkType::Kind::Unbound, cache->unboundCount++)};
    for ( auto *t : types ) ret.push_back(t->getAstType());
    return ret;
  }

  Func *realize( ast::types::FuncType *fn, const std::vector<ast::types::TypePtr> &args,
                 const std::vector<ast::types::TypePtr> &generics, ast::types::ClassType *parent, std::string &why ) {
    return speculation.run([&]() { return cache->realizeFunction(fn, args, generics, parent); }, why);
  }

  // A function of the debugger's stdlib module, realized for these argument types (and type arguments)
  Func *helper( const std::string &name, const std::vector<Type *> &types, std::string &why,
                const std::vector<Type *> &generics = {} ) {
    if ( !typed(types) || !typed(generics) ) {
      why = "a value of a type the type checker does not know";
      return nullptr;
    }
    auto key = name;
    for ( auto *t : types ) key += "|" + t->getName();
    for ( auto *t : generics ) key += "#" + t->getName();
    auto hit = helpers.find(key);
    if ( hit != helpers.end() ) return hit->second;
    auto miss = noHelpers.find(key);
    if ( miss != noHelpers.end() ) {
      why = miss->second;
      return nullptr;
    }
    auto *fn = findFunction(helperModules, name);
    if ( !fn ) {
      why = "the debugger's stdlib module (sequre.debugger) has no " + name;
      return nullptr;
    }
    std::vector<ast::types::TypePtr> typeArguments;
    for ( auto *t : generics ) typeArguments.push_back(t->getAstType());
    auto *f = realize(fn, astTypes(types), typeArguments, nullptr, why);
    if ( f )
      helpers[key] = f;
    else
      noHelpers[key] = why;
    return f;
  }
};

// ---- One @debug function ---------------------------------------------------------------------------------------
class Instrumenter {
  Shared &shared;
  Module *M;
  ast::Cache *cache;
  BodiedFunc *func;
  Var *mpc;
  Var *onVar;                // whether the checks run in this call of the function
  Var *epochVar;             // the count of changes (see the header)
  Var *preVar = nullptr;     // the global PRG stream's state before the current statement
  Var *okVar = nullptr;      // whether the current statement's twin ran through
  Var *errorVar = nullptr;   // the exception it raised otherwise
  Var *ageVar = nullptr;     // the state of a twin that only names or packs others

  struct Twin {
    Var *value;
    Var *state;
  };
  std::map<codon::ir::id_t, Twin> twins;   // a secure variable -> its plaintext twin
  std::vector<Var *> states;
  // Variables that more than one statement gives a value (an assignment in a branch or a loop after another, an
  // update like x += y): their plaintext values may differ in type from one statement to the next, so their twins
  // have the type of a reveal, which holds them all
  std::set<codon::ir::id_t> reassigned;
  int lastLine = 0;

  // A public value the statement computes and its plaintext version must not compute again, or a public object the
  // statement gives to a callee. The statement keeps it where it is:
  //     value   ->   (kept = value; stream = before(mpc, on); copy = snapshot(kept, on); kept)
  struct Capture {
    Value *user;    // the node of the statement that uses the value
    Value *value;
    Var *kept;      // what the value was (nullptr: it can be read again, and only a copy is taken)
    Var *stream;    // where the global PRG stream was after it (nullptr: it draws nothing)
    Var *copy;      // its copy for a callee's plaintext version (nullptr: none is needed)
    Func *snapshot;
  };

  // What building a statement's twin asks for around the statement
  struct Around {
    struct Reading {
      Var *secure;
      Var *assigned;   // Codon's flag for a variable that may hold nothing here (nullptr: it holds a value)
    };
    std::vector<Reading> reads;          // secure variables whose twins the plaintext version reads
    std::vector<Value *> given;          // twins that start from the secure run before the statement
    std::vector<Capture> captures;
    std::vector<Value *> late;           // twins of secure values the statement makes from public ones
    std::set<codon::ir::id_t> nested;    // secure variables the statement has assigned inside its expressions
    bool conditional = false;            // inside a branch of a conditional expression

    bool plain() const { return given.empty() && captures.empty() && late.empty(); }

    void read( Var *secure, Var *assigned ) {
      for ( auto &r : reads )
        if ( r.secure->getId() == secure->getId() ) {
          if ( !assigned ) r.assigned = nullptr;
          return;
        }
      reads.push_back({secure, assigned});
    }

    struct Mark {
      size_t reads, given, captures, late;
    };
    Mark mark() const { return {reads.size(), given.size(), captures.size(), late.size()}; }
    void reset( const Mark &m ) {
      reads.resize(m.reads);
      given.resize(m.given);
      captures.resize(m.captures);
      late.resize(m.late);
    }
  };

  // What a statement may do to secure variables besides assigning its target
  struct Effects {
    std::vector<Var *> nested;   // variables it assigns inside its expressions (x in `f(x := g(y))`) or its loops
    std::vector<Var *> passed;   // variables it gives to something that may change them in place
    bool bump = false;           // whether it may change a secure value in place at all
  };

public:
  int checked = 0, unchecked = 0, inputs = 0;

  Instrumenter( Shared &shared, BodiedFunc *f, Var *mpc )
      : shared(shared), M(shared.M), cache(shared.cache), func(f), mpc(mpc) {
    onVar = newVar(M->getBoolType(), "debug_on");
    epochVar = newVar(M->getIntType(), "debug_epoch");
  }

  // -- types --

  // The type of t's plaintext twin; nullptr when t holds secure data the debugger cannot reveal (a class with secure
  // fields, an Optional, a dict); t itself when it holds none.
  Type *twinType( Type *t ) {
    if ( !t || !hasSecureContainer(t) ) return t;
    auto key = std::make_pair(mpc->getType(), t);
    auto found = shared.twinTypes.find(key);
    if ( found != shared.twinTypes.end() ) return found->second;
    Type *twin = nullptr;
    if ( auto *pointer = cast<PointerType>(t) ) {
      if ( auto *base = twinType(pointer->getBase()) ) twin = M->getPointerType(base);
    } else if ( isSecureContainer(t) || isTupleType(t) || isListType(t) ) {
      std::string why;
      if ( auto *reveal = shared.helper("reveal", {mpc->getType(), t}, why) ) {
        twin = util::getReturnType(reveal);
        if ( hasSecureContainer(twin) ) twin = nullptr;   // a member the reveal passed through
      }
    }
    shared.twinTypes[key] = twin;
    return twin;
  }

  bool tracked( Type *t ) { return t && hasSecureContainer(t) && twinType(t) != nullptr; }

  bool opaque( Type *t ) { return t && hasSecureContainer(t) && twinType(t) == nullptr; }

  // A secure variable of this function that the debugger keeps a twin of
  bool local( Var *v ) { return v && !v->isGlobal() && !isA<Func>(v) && tracked(v->getType()); }

  // Types whose values cannot be changed: one may be handed to a callee twice
  bool sharable( Type *t ) {
    if ( !t ) return false;
    auto found = shared.sharable.find(t);
    if ( found != shared.sharable.end() ) return found->second;
    shared.sharable[t] = false;   // a type that contains itself is a class
    bool result = false;
    if ( isA<PrimitiveType>(t) || isA<FuncType>(t) || t->is(M->getStringType()) || t->is(M->getNoneType()) ) {
      result = true;
    } else if ( auto *optional = cast<OptionalType>(t) ) {
      result = sharable(optional->getBase());
    } else if ( auto *record = cast<RecordType>(t) ) {
      result = true;
      for ( auto &field : *record ) result = result && sharable(field.getType());
    }
    shared.sharable[t] = result;
    return result;
  }

  // Types whose methods neither change their receiver nor anything else: evaluating such a call twice is harmless
  bool effectless( Type *t ) {
    if ( !t ) return false;
    if ( isA<PrimitiveType>(t) || isA<OptionalType>(t) || t->is(M->getStringType()) || t->is(M->getNoneType()) )
      return true;
    auto base = baseName(t->getName());
    return base == "Tuple" || endsWith(base, ".slice.Slice.0") || endsWith(base, ".slice.slice.0");
  }

  Var *newVar( Type *type, const std::string &name ) {
    auto *var = M->Nr<Var>(type, false, false, false, name);
    func->push_back(var);
    return var;
  }

  Value *read( Var *v ) { return M->Nr<VarValue>(v); }

  Value *copyOf( Value *v ) {
    util::CloneVisitor cv(M);
    return cv.clone(v);
  }

  Flow *block( std::initializer_list<Value *> statements = {} ) {
    auto *series = M->Nr<SeriesFlow>("debug");
    for ( auto *s : statements ) series->push_back(s);
    return series;
  }

  // -- labels --

  std::string site( Value *at, const std::string &what ) {
    auto src = at->getSrcInfo();
    if ( src.line > 0 ) lastLine = src.line;
    auto file = src.line > 0 ? src.file.str() : func->getSrcInfo().file.str();
    return fileName(file) + ":" + std::to_string(lastLine) + " " + func->getUnmangledName() + ": " + what;
  }

  static std::string describe( Var *v ) {
    auto name = userName(v);
    return name.empty() ? "(unpacked value)" : name;
  }

  // How the source spells a call made for its effect: `x[...] =` and `x +=` for the operators (x: the variable they
  // change), `recv.name()` for a method, `name()` for a function
  static std::string spell( CallInstr *call, Func *callee, const std::string &changed ) {
    static const std::map<std::string, std::string> operators = {
      {"__setitem__", "[...] ="}, {"__delitem__", "[...] (del)"}, {"__iadd__", " +="},      {"__isub__", " -="},
      {"__imul__", " *="},        {"__itruediv__", " /="},        {"__imatmul__", " @="},   {"__ipow__", " **="},
      {"__ifloordiv__", " //="},  {"__imod__", " %="},            {"__iand__", " &="},      {"__ior__", " |="},
      {"__ixor__", " ^="},        {"__ilshift__", " <<="},        {"__irshift__", " >>="},
    };
    auto name = callee ? callee->getUnmangledName() : std::string("call");
    auto found = operators.find(name);
    if ( found != operators.end() && !changed.empty() ) return changed + found->second;
    auto *receiver = call->numArgs() > 0 ? asRead(call->front()) : nullptr;
    if ( callee && receiver && callee->getParentType() && receiver->getVar()->getType()->is(callee->getParentType()) ) {
      auto who = userName(receiver->getVar());
      if ( !who.empty() ) return who + "." + name + "()";
    }
    return name + "()";
  }

  // The label of what a call made for its effect leaves in the variable `changed`
  static std::string inPlace( CallInstr *call, Func *callee, const std::string &changed ) {
    auto spelled = spell(call, callee, changed);
    if ( spelled.rfind(changed, 0) == 0 ) return spelled;   // x[...] =, x +=, x.append()
    return changed + " (after " + spelled + ")";
  }

  // -- helper calls --

  Value *mpcValue() { return read(mpc); }

  Func *mustHelper( const std::string &name, const std::vector<Type *> &types, const std::vector<Type *> &generics = {} ) {
    std::string why;
    auto *f = shared.helper(name, types, why, generics);
    if ( !f ) refuse(func, "internal error: cannot realize the debugger's " + name + " (" + why + ")");
    return f;
  }

  Value *intOp( const std::string &op, Value *a, Value *b ) {
    auto *type = M->getIntType();
    auto *f = M->getOrRealizeMethod(type, op, {type, type});
    if ( !f ) refuse(func, "internal error: int has no " + op);
    return util::call(f, {a, b});
  }

  Flow *switched( Flow *statements ) { return M->Nr<IfFlow>(read(onVar), statements); }

  // -- twins --

  // Whether a twin of the type `twin` can take what a reveal of a `secure` gives
  bool steppable( Type *secure, Type *twin ) {
    std::string why;
    auto *f = shared.helper("stepped", {mpc->getType(), secure, twin}, why);
    return f && util::getReturnType(f)->is(twin);
  }

  // The twin of `secure`, made where the pass first needs it. natural: the type of the plaintext value that this
  // first statement gives it (a secure tensor's twin takes it; a tuple's or a list's has the type of a reveal).
  Twin &twinOf( Var *secure, Type *natural = nullptr ) {
    auto it = twins.find(secure->getId());
    if ( it != twins.end() ) return it->second;
    auto *type = twinType(secure->getType());
    if ( natural && !natural->is(type) && isSecureContainer(secure->getType()) &&
         !reassigned.count(secure->getId()) && steppable(secure->getType(), natural) )
      type = natural;
    auto name = userName(secure);
    if ( name.empty() ) name = "value";
    auto *state = newVar(M->getIntType(), "debug_state_" + name);
    states.push_back(state);
    return twins[secure->getId()] = {newVar(type, "debug_twin_" + name), state};
  }

  Value *synced( Twin &twin ) { return M->Nr<AssignInstr>(twin.state, read(epochVar)); }

  Value *lost( Var *secure ) { return M->Nr<AssignInstr>(twinOf(secure).state, M->getInt(-1)); }

  Value *bump() { return M->Nr<AssignInstr>(epochVar, intOp("__add__", read(epochVar), M->getInt(1))); }

  // `value` in the type `target`: itself, or converted by the debugger's fit() where the twin has another type than
  // the value (another rank or element type); nullptr when there is no conversion
  Value *fitted( Value *value, Type *target, std::string &why ) {
    if ( value->getType()->is(target) ) return value;
    std::string fitWhy;
    auto *f = shared.helper("fit", {value->getType()}, fitWhy, {target});
    if ( !f || !util::getReturnType(f)->is(target) ) {
      why = "its plaintext version gives a value of a kind (" + baseName(value->getType()->getName()) +
            ") that cannot stand for the secure one";
      return nullptr;
    }
    return util::call(f, {value});
  }

  // twin := value, where value comes from the secure run (in the type of a reveal)
  Value *fromSecureRun( Twin &twin, Value *value ) {
    std::string why;
    auto *v = fitted(value, twin.value->getType(), why);
    if ( !v ) refuse(func, "internal error: a plaintext copy cannot take what the secure run holds (" + why + ")");
    return M->Nr<AssignInstr>(twin.value, v);
  }

  // Whether every twin a plaintext version reads can be brought up to date (a pointer into a list of secure values,
  // which a loop over the list holds, cannot: it is read where the loop takes an element, and nowhere else)
  bool readable( const std::vector<Around::Reading> &reads, std::string &why ) {
    for ( auto &reading : reads ) {
      auto *secure = reading.secure;
      auto *twinsType = twinOf(secure).value->getType();
      std::string ignored;
      if ( !shared.helper("restarted", {mpc->getType(), secure->getType()}, ignored, {twinsType}) ||
           !shared.helper("stepped", {mpc->getType(), secure->getType(), twinsType}, ignored) ) {
        why = "it uses " + describe(secure) + ", a value the debugger cannot read again from the secure run";
        return false;
      }
    }
    return true;
  }

  // Brings the twin of `secure` up to date before a statement whose plaintext version reads it (see the header)
  void refresh( SeriesFlow *into, Var *secure ) {
    auto &twin = twinOf(secure);
    auto *twinsType = twin.value->getType();
    auto *restarted = mustHelper("restarted", {mpc->getType(), secure->getType()}, {twinsType});
    auto *stepped = mustHelper("stepped", {mpc->getType(), secure->getType(), twinsType});
    auto *restart = block({M->Nr<AssignInstr>(twin.value, util::call(restarted, {mpcValue(), read(secure)}))});
    auto *step =
      block({M->Nr<AssignInstr>(twin.value, util::call(stepped, {mpcValue(), read(secure), read(twin.value)}))});
    auto *update =
      block({M->Nr<IfFlow>(intOp("__lt__", read(twin.state), M->getInt(0)), restart, step), synced(twin)});
    into->push_back(M->Nr<IfFlow>(intOp("__ne__", read(twin.state), read(epochVar)), update));
  }

  // -- resolving the twin of a call --

  static bool sameSrc( const codon::SrcInfo &a, const codon::SrcInfo &b ) {
    return a.file == b.file && a.line == b.line && a.col == b.col;
  }

  static bool mentions( const std::string &text, const std::string &name ) {
    auto word = []( char c ) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; };
    for ( size_t pos = text.find(name); pos != std::string::npos; pos = text.find(name, pos + 1) ) {
      auto before = pos == 0 ? ' ' : text[pos - 1];
      auto after = pos + name.size() >= text.size() ? ' ' : text[pos + name.size()];
      if ( !word(before) && !word(after) ) return true;
    }
    return false;
  }

  static ast::types::FuncType *realizedType( Func *f ) {
    auto type = f->getType() ? f->getType()->getAstType() : nullptr;
    auto *realized = type ? type->getFunc() : nullptr;
    return realized && realized->ast ? realized : nullptr;
  }

  static bool isProperty( Func *f ) {
    auto *realized = realizedType(f);
    return realized && realized->ast->hasAttribute(ast::Attr::Property);
  }

  // Whether a static argument of the secure call has the value its declaration gives it by default
  static bool isDefault( const ast::types::ClassType::Generic &g, ast::Expr *def ) {
    if ( !def ) return false;
    if ( auto *b = ast::cast<ast::BoolExpr>(def) ) {
      auto s = g.type->getBoolStatic();
      return s && s->value == b->getValue();
    }
    if ( auto *i = ast::cast<ast::IntExpr>(def) ) {
      auto s = g.type->getIntStatic();
      return s && s->value == i->getValue();
    }
    if ( auto *str = ast::cast<ast::StringExpr>(def) ) {
      auto s = g.type->getStrStatic();
      return s && s->value == str->getValue();
    }
    return true;   // not a literal: taken to be the default
  }

  // A method of a secure class (or of a list or tuple of secure values) called on a twin. Codon resolves the call as
  // it would in the user's code, inside a generated wrapper:
  //     def w(a0, a1, T0: type): return a0.name(a1, T0)
  // so the twin's class supplies its own overloads and defaults. The arguments the secure call took from the secure
  // method's defaults are left out (their source position is the default's, not the call's). Declared type arguments
  // that the value arguments do not determine are passed on (x.astype(float)).
  Func *methodTwin( Func *callee, CallInstr *call, std::vector<Value *> &args, std::string &why ) {
    auto *realized = realizedType(callee);
    if ( !realized ) {
      why = "its definition is not available";
      return nullptr;
    }
    auto *fn = realized->ast;
    auto name = callee->getUnmangledName();

    std::vector<Value *> original(call->begin(), call->end());
    std::vector<Value *> kept;
    std::vector<ast::types::TypePtr> generics;
    std::string params, callArgs, shape;
    size_t irIndex = 0, genericIndex = 0, valueIndex = 0;
    bool omitted = false;
    auto addArg = [&]( const std::string &text ) { callArgs += (callArgs.empty() ? "" : ", ") + text; };

    std::string valueTypes;
    for ( size_t i = 0; i < fn->size(); i++ )
      if ( (*fn)[i].isValue() && (*fn)[i].getType() ) valueTypes += " " + (*fn)[i].getType()->toString(0);

    for ( size_t i = 0; i < fn->size(); i++ ) {
      auto &p = (*fn)[i];
      auto [stars, starred] = p.getNameWithStars();
      auto user = shared.sourceName(starred);
      if ( p.isValue() ) {
        if ( valueIndex >= realized->size() || (*realized)[valueIndex]->getFunc() ) {
          why = "it takes a function as an argument";
          return nullptr;
        }
        valueIndex++;
        if ( irIndex >= original.size() ) {
          why = "its arguments do not line up with its definition";
          return nullptr;
        }
        auto *secureArg = original[irIndex];
        auto *twinArg = args[irIndex];
        auto index = irIndex++;
        if ( index == 0 ) {
          params = "a0";
          kept.push_back(twinArg);
          continue;
        }
        if ( p.getDefault() && sameSrc(secureArg->getSrcInfo(), p.getDefault()->getSrcInfo()) ) {
          omitted = true;
          shape += "-";
          continue;
        }
        auto parameter = "a" + std::to_string(index);
        params += ", " + parameter;
        kept.push_back(twinArg);
        if ( stars == 1 )
          addArg("*" + parameter);
        else if ( stars == 2 )
          addArg("**" + parameter);
        else
          addArg(omitted ? user + "=" + parameter : parameter);
        shape += stars ? std::string(stars, '*') : (omitted ? "k:" + user + "," : "p");
      } else {
        if ( genericIndex >= realized->funcGenerics.size() ) break;
        auto &g = realized->funcGenerics[genericIndex++];
        if ( p.isHiddenGeneric() || user == "Self" || !g.type ) continue;
        if ( mentions(valueTypes, user) ) continue;   // the value arguments determine it
        bool isStatic = g.staticKind != ast::types::LiteralKind::Runtime;
        if ( p.getDefault() && (!isStatic || isDefault(g, p.getDefault())) ) {
          omitted = true;
          shape += "-";
          continue;
        }
        auto parameter = (isStatic ? "K" : "T") + std::to_string(generics.size());
        if ( g.staticKind == ast::types::LiteralKind::Int )
          params += ", " + parameter + ": Static[int]";
        else if ( g.staticKind == ast::types::LiteralKind::String )
          params += ", " + parameter + ": Static[str]";
        else if ( g.staticKind == ast::types::LiteralKind::Bool )
          params += ", " + parameter + ": Static[bool]";
        else
          params += ", " + parameter + ": type";
        addArg((isStatic || omitted) ? user + "=" + parameter : parameter);
        generics.push_back(g.type);
        shape += (isStatic ? "K" : "T") + std::string(omitted || isStatic ? ":" + user + "," : "");
      }
    }
    if ( irIndex != original.size() ) {
      why = "its arguments do not line up with its definition";
      return nullptr;
    }

    bool property = fn->hasAttribute(ast::Attr::Property);
    auto key = name + (property ? "@" : "(") + shape;
    auto found = shared.wrappers.find(key);
    std::string wrapperName;
    if ( found == shared.wrappers.end() ) {
      wrapperName = WRAPPER_PREFIX + std::to_string(shared.wrappers.size());
      auto code = "def " + wrapperName + "(" + params + "):\n    return a0." + name +
                  (property ? "" : "(" + callArgs + ")") + "\n";
      if ( logging() ) std::cerr << "    wrapper " << code;
      try {
        M->parseCode(code);
      } catch ( const codon::exc::ParserException &e ) {
        why = "internal error: the wrapper of " + name + " does not parse";
        return nullptr;
      }
      shared.wrappers[key] = wrapperName;
    } else {
      wrapperName = found->second;
    }
    auto item = cache->imports[MAIN_IMPORT].ctx->find(wrapperName);
    auto *wrapper = item && item->type ? item->type->getFunc() : nullptr;
    if ( !wrapper ) {
      why = "internal error: the wrapper of " + name + " is missing";
      return nullptr;
    }
    std::vector<Type *> types;
    for ( auto *a : kept ) types.push_back(a->getType());
    auto *f = shared.realize(wrapper, shared.astTypes(types), generics, nullptr, why);
    if ( f ) args = kept;
    return f;
  }

  // Any other function: the same generic function, realized for the twins' types. Function-valued parameters are not
  // IR arguments: their types pass through. The call's type arguments pass through where they do not come from the
  // secure types (a first try keeps the plain ones, a second only the static ones, a third none).
  Func *genericTwin( Func *callee, const std::vector<Type *> &types, std::string &why ) {
    auto *realized = realizedType(callee);
    if ( !realized ) {
      why = "its definition is not available";
      return nullptr;
    }
    auto found = cache->functions.find(realized->ast->getName());
    if ( found == cache->functions.end() || !found->second.type ) {
      why = "its definition is not available";
      return nullptr;
    }
    auto *generic = found->second.type.get();

    auto args = shared.astTypes({});
    size_t next = 0;
    for ( size_t j = 0; j < realized->size(); j++ ) {
      if ( (*realized)[j]->getFunc() ) {
        args.push_back((*realized)[j]->shared_from_this());
      } else {
        if ( next >= types.size() ) {
          why = "its arguments do not line up with its definition";
          return nullptr;
        }
        args.push_back(types[next++]->getAstType());
      }
    }
    if ( next != types.size() ) {
      why = "its arguments do not line up with its definition";
      return nullptr;
    }

    // The class of a method stays, unless it is itself a class of secure values (then the twin's first argument
    // brings its own)
    ast::types::ClassType *parent = nullptr;
    if ( realized->funcParent && !(callee->getParentType() && hasSecureContainer(callee->getParentType())) )
      parent = realized->funcParent->getClass();

    auto unbound = [&]() -> ast::types::TypePtr {
      return std::make_shared<ast::types::LinkType>(cache, ast::types::LinkType::Kind::Unbound, cache->unboundCount++);
    };
    bool anyStatic = false, anyPlain = false;
    for ( auto &g : realized->funcGenerics ) {
      if ( !g.type ) continue;
      if ( g.staticKind != ast::types::LiteralKind::Runtime )
        anyStatic = true;
      else if ( !hasSecureContainerName(g.type->realizedName()) )
        anyPlain = true;
    }
    for ( int keep = 2; keep >= 0; --keep ) {   // 2: static and plain type arguments, 1: static ones, 0: none
      if ( (keep == 2 && !anyPlain) || (keep == 1 && !anyStatic) ) continue;
      std::vector<ast::types::TypePtr> generics;
      if ( keep > 0 )
        for ( auto &g : realized->funcGenerics ) {
          bool isStatic = g.type && g.staticKind != ast::types::LiteralKind::Runtime;
          bool isPlain = g.type && !isStatic && !hasSecureContainerName(g.type->realizedName());
          generics.push_back((isStatic || (keep == 2 && isPlain)) ? g.type : unbound());
        }
      std::string attemptWhy;
      if ( auto *f = shared.realize(generic, args, generics, parent, attemptWhy) ) return f;
      if ( why.empty() || keep == 0 ) why = attemptWhy;
    }
    return nullptr;
  }

  // A constructor or static method of a list or tuple of secure values (List[Sharetensor].__new__()): the method of
  // that name on the twin's type
  Func *staticTwin( Func *callee, const std::vector<Type *> &types, std::string &why ) {
    auto *twinParent = twinType(callee->getParentType());
    auto astType = twinParent ? twinParent->getAstType() : nullptr;
    auto *cls = astType ? astType->getClass() : nullptr;
    if ( !cls ) return nullptr;
    std::vector<ast::types::Type *> astArgs;
    for ( auto *t : types ) astArgs.push_back(t->getAstType().get());
    auto name = callee->getUnmangledName();
    return shared.speculation.run(
      [&]() -> Func * {
        auto *method = cache->findMethod(cls, name, astArgs);
        if ( !method ) return nullptr;
        return cache->realizeFunction(method, shared.astTypes(types), {}, cls);
      },
      why);
  }

  // The function that plays callee's part for the twins of the call's arguments (args; a method's wrapper drops the
  // ones the secure call took from defaults)
  Func *resolve( Func *callee, CallInstr *call, std::vector<Value *> &args, std::string &why ) {
    auto name = callee->getUnmangledName();
    std::vector<Type *> types;
    for ( auto *a : args ) types.push_back(a->getType());
    if ( !Shared::typed(types) ) {
      why = "it takes a value of a type the type checker does not know";
      return nullptr;
    }

    // An operator: Codon resolves it afresh inside a generic function of the debugger's module
    if ( auto *fn = shared.findFunction(helperModules, TWIN_OPERATOR_PREFIX + name) )
      return shared.realize(fn, shared.astTypes(types), {}, nullptr, why);

    auto *parent = callee->getParentType();
    if ( parent && hasSecureContainer(parent) ) {
      bool receiver = call->numArgs() > 0 && call->front()->getType()->is(parent);
      if ( receiver ) return methodTwin(callee, call, args, why);
      if ( !isSecureContainer(parent) ) {
        std::string staticWhy;
        if ( auto *f = staticTwin(callee, types, staticWhy) ) return f;
      }
    }
    return genericTwin(callee, types, why);
  }

  // resolve, remembered per callee and twin types (a loop body repeats the same calls)
  Func *resolveCached( Func *callee, CallInstr *call, std::vector<Value *> &args, std::string &why ) {
    bool method = callee->getParentType() && hasSecureContainer(callee->getParentType()) && call->numArgs() > 0 &&
                  call->front()->getType()->is(callee->getParentType());
    bool op = shared.findFunction(helperModules, TWIN_OPERATOR_PREFIX + callee->getUnmangledName()) != nullptr;
    if ( method && !op ) return resolve(callee, call, args, why);   // a wrapper may drop arguments
    auto key = std::to_string(callee->getId());
    for ( auto *a : args ) key += "|" + a->getType()->getName();
    auto hit = shared.resolved.find(key);
    if ( hit != shared.resolved.end() ) return hit->second;
    auto miss = shared.unresolved.find(key);
    if ( miss != shared.unresolved.end() ) {
      why = miss->second;
      return nullptr;
    }
    auto *f = resolve(callee, call, args, why);
    if ( f )
      shared.resolved[key] = f;
    else
      shared.unresolved[key] = why;
    return f;
  }

  // -- what an expression is --

  bool usesSecure( Value *v ) {
    if ( auto *vv = cast<VarValue>(v) ) return hasSecureContainer(vv->getVar()->getType());
    if ( hasSecureContainer(v->getType()) ) return true;
    for ( auto *u : v->getUsedValues() )
      if ( usesSecure(u) ) return true;
    return false;
  }

  bool hasCall( Value *v ) {
    if ( isA<CallInstr>(v) || isA<Flow>(v) ) return true;
    for ( auto *u : v->getUsedValues() )
      if ( hasCall(u) ) return true;
    return false;
  }

  // Whether v can be evaluated again with the same result and no effect: a variable or a constant, a field of a
  // value that cannot change, a call on such values of a type whose methods change nothing (a slice, a tuple, a sum
  // of two integers)
  bool repeatable( Value *v ) {
    if ( asRead(v) || isA<Const>(v) ) return true;
    if ( auto *ext = cast<ExtractInstr>(v) )
      return isA<RecordType>(ext->getVal()->getType()) && repeatable(ext->getVal());
    if ( auto *ter = cast<TernaryInstr>(v) )
      return repeatable(ter->getCond()) && repeatable(ter->getTrueValue()) && repeatable(ter->getFalseValue());
    if ( auto *call = cast<CallInstr>(v) ) {
      auto *callee = util::getFunc(call->getCallee());
      if ( !callee ) return false;
      bool constructs = callee->getUnmangledName() == Module::NEW_MAGIC_NAME && effectless(call->getType());
      if ( !effectless(callee->getParentType()) && !constructs ) return false;
      for ( auto *arg : *call )
        if ( !repeatable(arg) ) return false;
      return true;
    }
    return false;
  }

  // Whether a call builds or reads a list or tuple of secure values (its twin does the same with their twins)
  bool buildsContainer( Func *callee ) {
    auto *parent = callee ? callee->getParentType() : nullptr;
    return parent && hasSecureContainer(parent) && !isSecureContainer(parent);
  }

  // Codon's own helpers for `a, (b, c) = ...` and `a, *rest = ...`: they take a tuple or a list apart
  static bool isUnpacking( Func *callee ) {
    static const std::string list = "std.internal.types.collections.list.List.0.";
    auto name = callee->getName();
    return name.rfind(list + "_unpack", 0) == 0 || name.rfind(list + "_as_list", 0) == 0;
  }

  // Whether an assignment is what Codon makes of `del x` for a variable x: x = type(x)(), a new value of x's own type
  // made without arguments (`x = T()` written out reads the same)
  static bool emptied( AssignInstr *assign ) {
    auto *flow = cast<FlowInstr>(assign->getRhs());
    auto *series = flow ? cast<SeriesFlow>(flow->getFlow()) : nullptr;
    auto *made = flow ? cast<VarValue>(flow->getValue()) : nullptr;
    if ( !series || !made || !userName(made->getVar()).empty() || !made->getType()->is(assign->getLhs()->getType()) )
      return false;
    std::vector<Value *> statements(series->begin(), series->end());
    auto *allocated = statements.size() == 2 ? cast<AssignInstr>(statements[0]) : nullptr;
    auto *init = statements.size() == 2 ? cast<CallInstr>(statements[1]) : nullptr;
    auto *allocation = allocated ? cast<CallInstr>(allocated->getRhs()) : nullptr;
    if ( !allocation || !init || allocation->numArgs() != 0 || init->numArgs() != 1 ||
         allocated->getLhs()->getId() != made->getVar()->getId() )
      return false;
    auto *newFunc = util::getFunc(allocation->getCallee());
    auto *initFunc = util::getFunc(init->getCallee());
    auto *self = cast<VarValue>(init->front());
    return newFunc && initFunc && self && self->getVar()->getId() == made->getVar()->getId() &&
           newFunc->getUnmangledName() == Module::NEW_MAGIC_NAME &&
           initFunc->getUnmangledName() == Module::INIT_MAGIC_NAME;
  }

  // Codon's zip, enumerate, reversed and iter: they read what they are given
  static bool isIteratorBuilder( Func *callee ) {
    static const std::string builtin = "std.internal.builtin.";
    auto name = callee->getName();
    for ( const auto *function : {"zip", "enumerate", "reversed", "iter"} )
      if ( name.rfind(builtin + function + ".", 0) == 0 ) return true;
    return false;
  }

  // Whether a call draws secret randomness (see drawingMethods)
  static bool draws( Func *callee ) {
    return callee && callee->getParentType() && isSecureContainer(callee->getParentType()) &&
           drawingMethods.count(callee->getUnmangledName());
  }

  // Whether a loop's iterator is a generator made elsewhere: what advancing it does is not in sight
  bool heldGenerator( Value *iterator ) {
    if ( auto *call = cast<CallInstr>(iterator) ) {
      for ( auto *arg : *call )
        if ( isA<GeneratorType>(arg->getType()) && heldGenerator(arg) ) return true;
      return false;
    }
    return isA<GeneratorType>(iterator->getType());
  }

  // Whether a call may change, in place, a secure value it is given. Operators other than the ones in place do not,
  // nor do properties and the secure types' methods known to only read.
  bool changing( Func *callee ) {
    auto name = callee->getUnmangledName();
    if ( inPlaceOperators.count(name) ) return true;
    if ( isUnpacking(callee) || isIteratorBuilder(callee) ) return false;
    if ( isOperatorName(name) ) return name == "__call__";
    if ( isProperty(callee) ) return false;
    if ( callee->getParentType() && isSecureContainer(callee->getParentType()) && readOnlyMethods.count(name) )
      return false;
    return true;
  }

  // The variable a value names or is a part of (x, x.item, xs[i], x.T), if any
  Var *rootVariable( Value *v ) {
    if ( auto *vv = asRead(v) ) return vv->getVar();
    if ( auto *ext = cast<ExtractInstr>(v) ) return rootVariable(ext->getVal());
    if ( auto *call = cast<CallInstr>(v) ) {
      auto *callee = util::getFunc(call->getCallee());
      if ( callee && call->numArgs() > 0 &&
           (callee->getUnmangledName() == Module::GETITEM_MAGIC_NAME || isProperty(callee)) )
        return rootVariable(call->front());
    }
    return nullptr;
  }

  // Whether v only reads a part of a variable (x.item, xs[i], x.shape): nothing is computed
  bool accessPath( Value *v ) {
    if ( asRead(v) ) return true;
    if ( auto *ext = cast<ExtractInstr>(v) ) return accessPath(ext->getVal());
    if ( auto *call = cast<CallInstr>(v) ) {
      auto *callee = util::getFunc(call->getCallee());
      if ( !callee || call->numArgs() == 0 ) return false;
      if ( callee->getUnmangledName() != Module::GETITEM_MAGIC_NAME && !isProperty(callee) ) return false;
      bool first = true;
      for ( auto *arg : *call ) {
        if ( first ? !accessPath(arg) : !repeatable(arg) ) return false;
        first = false;
      }
      return true;
    }
    return false;
  }

  // How the source spells a value that is a part of a variable: x, x.field, xs[...]
  std::string pathName( Value *v ) {
    if ( auto *vv = asRead(v) ) return describe(vv->getVar());
    if ( auto *ext = cast<ExtractInstr>(v) ) return pathName(ext->getVal()) + "." + ext->getField();
    if ( auto *call = cast<CallInstr>(v) ) {
      auto *callee = util::getFunc(call->getCallee());
      if ( callee && call->numArgs() > 0 )
        return pathName(call->front()) + (callee->getUnmangledName() == Module::GETITEM_MAGIC_NAME
                                            ? std::string("[...]")
                                            : "." + callee->getUnmangledName());
    }
    return "a value";
  }

  // The secure variables of this function that a piece of code assigns or mentions
  void mentioned( Value *v, std::vector<Var *> &found ) {
    for ( auto *var : v->getUsedVariables() )
      if ( local(var) ) addUnique(found, var);
    for ( auto *u : v->getUsedValues() ) mentioned(u, found);
  }

  void assignedInside( Value *v, std::vector<Var *> &found, bool top ) {
    if ( auto *assign = cast<AssignInstr>(v) ) {
      if ( !top && local(assign->getLhs()) ) addUnique(found, assign->getLhs());
    } else if ( auto *loop = cast<ForFlow>(v) ) {
      if ( local(loop->getVar()) ) addUnique(found, loop->getVar());
    }
    for ( auto *u : v->getUsedValues() ) assignedInside(u, found, false);
  }

  void changedInside( Value *v, Effects &fx ) {
    if ( auto *call = cast<CallInstr>(v) ) {
      auto *callee = util::getFunc(call->getCallee());
      bool secureArgument = false;
      for ( auto *arg : *call ) secureArgument = secureArgument || hasSecureContainer(arg->getType());
      if ( secureArgument && (!callee || changing(callee)) ) {
        auto name = callee ? callee->getUnmangledName() : std::string();
        // An operator in place and a list's method change their receiver; another call, whatever it is given
        bool listMethod = callee && buildsContainer(callee) && isListType(callee->getParentType());
        bool receiverOnly = callee && (inPlaceOperators.count(name) || listMethod);
        auto *receiver = call->numArgs() > 0 ? rootVariable(call->front()) : nullptr;
        // A list literal fills a temporary of its own: that changes nothing that was there before
        bool made = false;
        if ( listMethod && receiver && userName(receiver).empty() )
          for ( auto *v2 : fx.nested ) made = made || v2->getId() == receiver->getId();
        if ( !made ) {
          fx.bump = true;
          if ( receiverOnly ) {
            if ( local(receiver) ) addUnique(fx.passed, receiver);
          } else {
            for ( auto *arg : *call ) {
              auto *root = rootVariable(arg);
              if ( local(root) ) addUnique(fx.passed, root);
            }
          }
        }
      }
    } else if ( auto *insert = cast<InsertInstr>(v) ) {
      if ( hasSecureContainer(insert->getLhs()->getType()) ) {
        fx.bump = true;
        auto *root = rootVariable(insert->getLhs());
        if ( local(root) ) addUnique(fx.passed, root);
      }
    }
    for ( auto *u : v->getUsedValues() ) changedInside(u, fx);
  }

  // What the code at v may do to secure variables. top: v is a statement (its own target is not counted).
  Effects effects( Value *v, bool top ) {
    Effects fx;
    assignedInside(v, fx.nested, top);
    changedInside(v, fx);
    return fx;
  }

  static std::vector<Var *> both( const std::vector<Var *> &a, const std::vector<Var *> &b ) {
    auto all = a;
    for ( auto *v : b ) addUnique(all, v);
    return all;
  }

  // -- the twin of an expression --

  Var *streamVariable() {
    return newVar(util::getReturnType(mustHelper("before", {mpc->getType(), M->getBoolType()})), "debug_stream");
  }

  // The plaintext version's side of a capture: the kept value (or its copy), read after the global PRG stream is
  // put where the statement was at that point
  Value *captured( const Capture &c ) {
    Value *value = read(c.copy ? c.copy : c.kept);
    if ( !c.stream ) return value;
    auto *resume = mustHelper("resume", {mpc->getType(), c.stream->getType()});
    return M->Nr<FlowInstr>(block({util::call(resume, {mpcValue(), read(c.stream)})}), value);
  }

  // A public value v, used by `user`. handedOver: to a callee whose plaintext version runs the callee's own code
  // again, which may change what it is given.
  Value *publicValue( Value *user, Value *v, bool handedOver, Around &around, std::string &why ) {
    Func *snapshot = nullptr;
    if ( handedOver && !sharable(v->getType()) && !isMPCEnvType(v->getType()) ) {
      std::string copyWhy;
      snapshot = shared.helper("snapshot", {v->getType(), M->getBoolType()}, copyWhy);
      if ( !snapshot || !util::getReturnType(snapshot)->is(v->getType()) ) {
        auto *root = rootVariable(v);
        auto name = root ? userName(root) : std::string();
        why = "it gives a callee the public object" + (name.empty() ? std::string() : " " + name) +
              ", which the debugger cannot copy for the plaintext version (define __deepcopy__ for its type)";
        return nullptr;
      }
    }
    bool again = repeatable(v);
    if ( again && !snapshot ) return copyOf(v);
    Capture c{user, v, nullptr, nullptr, nullptr, snapshot};
    if ( !again ) {
      c.kept = newVar(v->getType(), "debug_kept");
      if ( hasCall(v) ) c.stream = streamVariable();
    }
    if ( snapshot ) c.copy = newVar(v->getType(), "debug_copy");
    around.captures.push_back(c);
    return captured(c);
  }

  // The twin of v, a value used by `user`; nullptr when it has none (why says what stopped it).
  Value *twin( Value *user, Value *v, Around &around, std::string &why ) {
    // A secure value read from where the debugger does not look (a global, a field of an object, an element of a
    // global list): it may change between two statements, so its twin starts from the secure run at every use
    if ( tracked(v->getType()) && accessPath(v) ) {
      auto *root = rootVariable(v);
      if ( root && (root->isGlobal() || opaque(root->getType())) ) {
        auto what = pathName(v) + (root->isGlobal() ? " (global)" : "");
        if ( around.conditional ) {
          why = "it reads " + what + " inside a conditional expression";
          return nullptr;
        }
        auto *tmp = newVar(twinType(v->getType()), "debug_twin_outside");
        auto *f = mustHelper("entered", {mpc->getType(), M->getStringType(), v->getType()});
        around.given.push_back(
          M->Nr<AssignInstr>(tmp, util::call(f, {mpcValue(), M->getString(site(user, what)), copyOf(v)})));
        ++inputs;
        return read(tmp);
      }
    }

    Var *assigned = nullptr;
    if ( auto *vv = asRead(v, &assigned) ) {
      auto *var = vv->getVar();
      if ( !hasSecureContainer(var->getType()) ) return read(var);
      if ( opaque(var->getType()) ) {
        why = "it uses " + describe(var) + ", a value of a type the debugger keeps no plaintext copy of";
        return nullptr;
      }
      if ( !around.nested.count(var->getId()) ) around.read(var, assigned);
      return read(twinOf(var).value);
    }

    if ( !usesSecure(v) ) return publicValue(user, v, false, around, why);

    if ( auto *call = cast<CallInstr>(v) ) {
      auto mark = around.mark();
      auto *t = twinCall(user, call, around, why);
      if ( t || hasSecureContainer(call->getType()) ) return t;
      // A public value that secure values go into, by a call with no plaintext version (x.reveal(mpc), a protocol
      // that opens something): it is public in the secure run, so the twin uses the run's own value
      around.reset(mark);
      why.clear();
      Capture c{user, call, newVar(call->getType(), "debug_kept"), streamVariable(), nullptr, nullptr};
      around.captures.push_back(c);
      return captured(c);
    }

    if ( auto *ter = cast<TernaryInstr>(v) ) {
      // The plaintext version takes the side the statement took
      auto *cond = ter->getCond();
      if ( hasSecureContainer(cond->getType()) ) {
        why = "a conditional expression whose condition is a secure value";
        return nullptr;
      }
      Value *taken = nullptr;
      if ( repeatable(cond) ) {
        taken = copyOf(cond);
      } else {
        Capture c{ter, cond, newVar(cond->getType(), "debug_kept"), hasCall(cond) ? streamVariable() : nullptr,
                  nullptr, nullptr};
        around.captures.push_back(c);
        taken = captured(c);
      }
      bool outer = around.conditional;
      around.conditional = true;
      auto *a = twin(ter, ter->getTrueValue(), around, why);
      auto *b = a ? twin(ter, ter->getFalseValue(), around, why) : nullptr;
      around.conditional = outer;
      if ( !a || !b ) return nullptr;
      if ( !a->getType()->is(b->getType()) ) {
        why = "the plaintext versions of a conditional expression's two sides have different types";
        return nullptr;
      }
      return M->Nr<TernaryInstr>(taken, a, b);
    }

    if ( auto *ext = cast<ExtractInstr>(v) ) {
      auto *inner = twin(ext, ext->getVal(), around, why);
      if ( !inner ) return nullptr;
      auto *membered = cast<MemberedType>(inner->getType());
      if ( !membered || !membered->getMemberType(ext->getField()) ) {
        why = "it reads the field " + ext->getField() + " of a secure value";
        return nullptr;
      }
      return M->Nr<ExtractInstr>(inner, ext->getField());
    }

    if ( auto *flow = cast<FlowInstr>(v) ) return twinFlow(flow, around, why);

    why = "an expression form the debugger does not follow";
    return nullptr;
  }

  // A secure value that no secure value goes into (an encryption, a protocol call on raw shares): the statement
  // keeps it, and its twin starts from the secure run once the statement has run
  Value *enteredValue( Value *user, CallInstr *call, Around &around, std::string &why ) {
    if ( around.conditional ) {
      why = "a secure value made inside a conditional expression";
      return nullptr;
    }
    auto *callee = util::getFunc(call->getCallee());
    Capture c{user, call, newVar(call->getType(), "debug_secure"), streamVariable(), nullptr, nullptr};
    around.captures.push_back(c);
    auto *twinVar = newVar(twinType(call->getType()), "debug_twin_secure");
    auto *f = mustHelper("entered", {mpc->getType(), M->getStringType(), call->getType()});
    auto what = (callee ? callee->getUnmangledName() : std::string("call")) + "() (a value made in this statement)";
    around.late.push_back(
      M->Nr<AssignInstr>(twinVar, util::call(f, {mpcValue(), M->getString(site(user, what)), read(c.kept)})));
    ++inputs;
    Capture reading = c;
    reading.kept = twinVar;
    return captured(reading);
  }

  Value *twinCall( Value *user, CallInstr *call, Around &around, std::string &why ) {
    auto *callee = util::getFunc(call->getCallee());
    if ( !callee ) {
      why = "a call through a function value";
      return nullptr;
    }
    auto name = callee->getUnmangledName();
    bool anySecureArg = false;
    for ( auto *arg : *call ) anySecureArg |= usesSecure(arg);
    if ( draws(callee) || (!anySecureArg && !buildsContainer(callee)) ) {
      // Its result is secure and nothing secure goes into it, or it is a secret random draw
      if ( !tracked(call->getType()) ) {
        why = "it makes a value of a type the debugger keeps no plaintext copy of";
        return nullptr;
      }
      return enteredValue(user, call, around, why);
    }

    // An operator and a property read the public values they are given; any other callee may change them
    bool handsOver = (!isOperatorName(name) || name == "__call__") && !isProperty(callee) && !buildsContainer(callee);
    bool packs = buildsContainer(callee);
    std::vector<Value *> args;
    for ( auto *arg : std::vector<Value *>(call->begin(), call->end()) ) {
      auto *t = usesSecure(arg) ? twin(call, arg, around, why) : publicValue(call, arg, handsOver, around, why);
      if ( !t ) return nullptr;
      // What goes into a list or a tuple of twins has the type of a reveal
      if ( packs && isSecureContainer(arg->getType()) ) {
        t = fitted(t, twinType(arg->getType()), why);
        if ( !t ) return nullptr;
      }
      args.push_back(t);
    }
    auto *target = resolveCached(callee, call, args, why);
    if ( logging() )
      std::cerr << "    " << (target ? "twin " : "none ") << name << " -> "
                << (target ? target->getName().substr(0, 100) : why) << "\n";
    if ( !target ) {
      why = name + "() has no plaintext version here: " + why;
      return nullptr;
    }
    auto *result = util::call(target, args);
    if ( hasSecureContainer(result->getType()) ) {
      why = name + "() gives a secure value for plaintext arguments";
      return nullptr;
    }
    return result;
  }

  // A statement expression without loops or branches (a list or tuple literal): the twin mirrors its statements
  Value *twinFlow( FlowInstr *flow, Around &around, std::string &why ) {
    auto *series = cast<SeriesFlow>(flow->getFlow());
    if ( !series ) {
      why = "an expression with a loop or a branch inside (a comprehension)";
      return nullptr;
    }
    for ( auto *s : *series )
      if ( isA<Flow>(s) ) {
        why = "an expression with a loop or a branch inside (a comprehension)";
        return nullptr;
      }
    auto *mirror = M->Nr<SeriesFlow>("debug_twin");
    for ( auto *s : std::vector<Value *>(series->begin(), series->end()) ) {
      if ( auto *assign = cast<AssignInstr>(s) ) {
        auto *lhs = assign->getLhs();
        if ( !hasSecureContainer(lhs->getType()) && !usesSecure(assign->getRhs()) ) {
          // A public temporary: the twin reads the same one (and the global PRG stream goes on from behind it)
          if ( hasCall(assign->getRhs()) ) {
            Capture c{assign, assign->getRhs(), newVar(lhs->getType(), "debug_kept"), streamVariable(), nullptr,
                      nullptr};
            around.captures.push_back(c);
            mirror->push_back(captured(c));
          }
          continue;
        }
        if ( !local(lhs) ) {
          why = "it assigns a value that the debugger keeps no plaintext copy of";
          return nullptr;
        }
        auto *t = twin(assign, assign->getRhs(), around, why);
        if ( !t ) return nullptr;
        auto &lhsTwin = twinOf(lhs, t->getType());
        auto *fit = fitted(t, lhsTwin.value->getType(), why);
        if ( !fit ) return nullptr;
        around.nested.insert(lhs->getId());
        mirror->push_back(M->Nr<AssignInstr>(lhsTwin.value, fit));
      } else if ( auto *call = cast<CallInstr>(s) ) {
        if ( !usesSecure(call) ) continue;   // ran once already, on public values
        auto *t = twinCall(series, call, around, why);
        if ( !t ) return nullptr;
        mirror->push_back(t);
      } else if ( usesSecure(s) ) {
        why = "an expression with a loop or a branch inside (a comprehension)";
        return nullptr;
      }
    }
    auto *value = twin(flow, flow->getValue(), around, why);
    if ( !value ) return nullptr;
    return M->Nr<FlowInstr>(mirror, value);
  }

  // -- statements --

  bool isListMethod( Func *callee ) { return buildsContainer(callee) && isListType(callee->getParentType()); }

  // Whether `secure = rhs` only names or packs values that already have twins (an alias, a tuple's item, a list's
  // element, a tuple or list of such): nothing is computed, so nothing is checked
  bool projection( Value *rhs ) {
    if ( asRead(rhs) ) return true;
    if ( auto *ext = cast<ExtractInstr>(rhs) ) return projection(ext->getVal());
    if ( auto *call = cast<CallInstr>(rhs) ) {
      auto *callee = util::getFunc(call->getCallee());
      if ( !callee ) return false;
      auto name = callee->getUnmangledName();
      bool item = buildsContainer(callee) && name == Module::GETITEM_MAGIC_NAME;
      bool tuple = name == Module::NEW_MAGIC_NAME && isTupleType(call->getType());
      bool list = isListMethod(callee) &&
                  (name == Module::NEW_MAGIC_NAME || name == Module::INIT_MAGIC_NAME || name == "append");
      if ( !item && !tuple && !list && !isUnpacking(callee) ) return false;
      for ( auto *arg : *call )
        if ( !repeatable(arg) && !projection(arg) ) return false;
      return true;
    }
    if ( auto *ter = cast<TernaryInstr>(rhs) )   // a choice between two such values
      return repeatable(ter->getCond()) && projection(ter->getTrueValue()) && projection(ter->getFalseValue());
    if ( auto *flowInstr = cast<FlowInstr>(rhs) ) {
      // A list literal: its statements make the list and append to it
      auto *series = cast<SeriesFlow>(flowInstr->getFlow());
      if ( !series ) return false;
      for ( auto *s : *series ) {
        if ( auto *assign = cast<AssignInstr>(s) ) {
          if ( !projection(assign->getRhs()) && !repeatable(assign->getRhs()) ) return false;
        } else if ( !projection(s) ) {
          return false;
        }
      }
      return projection(flowInstr->getValue());
    }
    return false;
  }

  // Whether a call only puts values that have twins into a list of secure values (xs.append(x), xs[i] = x)
  bool packs( CallInstr *call ) {
    auto *callee = util::getFunc(call->getCallee());
    if ( !callee || !isListMethod(callee) ) return false;
    auto name = callee->getUnmangledName();
    if ( name != "append" && name != Module::SETITEM_MAGIC_NAME ) return false;
    for ( auto *arg : *call )
      if ( !repeatable(arg) && !projection(arg) ) return false;
    return true;
  }

  // ok = False; try: body; ok = True; except BaseException as error: pass
  Flow *attempt( SeriesFlow *body ) {
    if ( !okVar ) {
      okVar = newVar(M->getBoolType(), "debug_ok");
      auto *errorType = M->getOrRealizeType(ast::getMangledClass("std.internal.types.error", "BaseException"));
      if ( !errorType ) refuse(func, "internal error: the exceptions' base class is not where the pass looks for it");
      errorVar = newVar(errorType, "debug_error");
    }
    body->push_back(M->Nr<AssignInstr>(okVar, M->getBool(true)));
    auto *tc = M->Nr<TryCatchFlow>(body, M->Nr<SeriesFlow>("debug_finally"));
    tc->push_back(TryCatchFlow::Catch(M->Nr<SeriesFlow>("debug_raised"), errorVar->getType(), errorVar));
    return block({M->Nr<AssignInstr>(okVar, M->getBool(false)), tc});
  }

  // One secure variable a statement leaves, the plaintext value to check it against, and its label
  struct Result {
    Var *secure;
    Value *plain;
    std::string label;
  };

  // What follows a statement whose twin was built: `twinStatements` compute the plaintext version, then each result
  // is checked (or, if the twin raised, starts again from the secure run)
  Flow *frame( SeriesFlow *twinStatements, const std::vector<Result> &results, std::string &why ) {
    struct Checked {
      Twin *twin;
      Func *check;
      Value *plain;
    };
    std::vector<Checked> checks;
    for ( auto &r : results ) {
      bool tensor = isSecureContainer(r.secure->getType());
      auto &twin = twinOf(r.secure, tensor ? r.plain->getType() : nullptr);
      // A tensor's plaintext value, in the type its twin has; a tuple or a list is compared member by member
      auto *plain = tensor ? fitted(r.plain, twin.value->getType(), why) : r.plain;
      if ( !plain ) return nullptr;
      auto *check =
        shared.helper("check", {mpc->getType(), M->getStringType(), r.secure->getType(), plain->getType()}, why);
      if ( !check ) {
        why = "its plaintext version cannot be compared with the secure value: " + why;
        return nullptr;
      }
      if ( !util::getReturnType(check)->is(twin.value->getType()) ) {
        why = "its plaintext version gives a value of a kind (" + baseName(plain->getType()->getName()) +
              ") that cannot stand for the secure one";
        return nullptr;
      }
      checks.push_back({&twin, check, plain});
    }

    auto *attempted = attempt(twinStatements);
    auto *passed = M->Nr<SeriesFlow>("debug_passed");
    auto *raised = M->Nr<SeriesFlow>("debug_raised");
    auto *settled = M->Nr<SeriesFlow>("debug");
    settled->push_back(attempted);
    settled->push_back(M->Nr<IfFlow>(read(okVar), passed, raised));
    for ( size_t i = 0; i < results.size(); i++ ) {
      auto &r = results[i];
      auto &c = checks[i];
      passed->push_back(M->Nr<AssignInstr>(
        c.twin->value, util::call(c.check, {mpcValue(), M->getString(r.label), read(r.secure), c.plain})));
      auto *f = mustHelper("raised", {mpc->getType(), M->getStringType(), r.secure->getType(), errorVar->getType()});
      raised->push_back(fromSecureRun(
        *c.twin, util::call(f, {mpcValue(), M->getString(r.label), read(r.secure), read(errorVar)})));
      settled->push_back(synced(*c.twin));
    }
    auto *end = mustHelper("end", {mpc->getType()});
    settled->push_back(util::call(end, {mpcValue()}));
    auto *begin = mustHelper("begin", {mpc->getType(), preVariable()->getType(), M->getBoolType()});
    return M->Nr<IfFlow>(util::call(begin, {mpcValue(), read(preVariable()), read(onVar)}), settled);
  }

  Var *preVariable() {
    if ( !preVar )
      preVar = newVar(util::getReturnType(mustHelper("before", {mpc->getType(), M->getBoolType()})), "debug_pre");
    return preVar;
  }

  Value *streamState() {
    auto *before = mustHelper("before", {mpc->getType(), M->getBoolType()});
    return util::call(before, {mpcValue(), read(onVar)});
  }

  // The statement keeps what its plaintext version needs of it (see Capture)
  void commit( Around &around ) {
    for ( auto &c : around.captures ) {
      auto *flow = M->Nr<SeriesFlow>("debug_kept");
      Value *result = c.value;
      Value *source = nullptr;
      if ( c.kept ) {
        flow->push_back(M->Nr<AssignInstr>(c.kept, c.value));
        if ( c.stream ) flow->push_back(M->Nr<AssignInstr>(c.stream, streamState()));
        result = read(c.kept);
        source = read(c.kept);
      } else {
        source = copyOf(c.value);
      }
      if ( c.copy )
        flow->push_back(M->Nr<AssignInstr>(c.copy, util::call(c.snapshot, {source, read(onVar)})));
      c.user->replaceUsedValue(c.value, M->Nr<FlowInstr>(flow, result));
    }
  }

  // Puts around the statement at `it` what its twin needs before it, and behind it: the count of changes going up
  // (bumped), the twins of the values it made, `after` (its check), and the twins it leaves without a use (lose).
  // Leaves `it` at the last inserted statement.
  template <typename It>
  void emit( SeriesFlow *series, It &it, Around &around, bool framed, bool bumped, const std::vector<Var *> &lose,
             Value *after ) {
    auto *before = M->Nr<SeriesFlow>("debug");
    for ( auto &reading : around.reads ) {
      if ( reading.assigned ) {
        auto *guarded = M->Nr<SeriesFlow>("debug");
        refresh(guarded, reading.secure);
        before->push_back(M->Nr<IfFlow>(read(reading.assigned), guarded));
      } else {
        refresh(before, reading.secure);
      }
    }
    for ( auto *s : around.given ) before->push_back(s);
    if ( before->begin() != before->end() ) it = std::next(series->insert(it, switched(before)));
    if ( framed ) it = std::next(series->insert(it, M->Nr<AssignInstr>(preVariable(), streamState())));
    commit(around);
    if ( bumped ) it = series->insert(std::next(it), bump());
    if ( !around.late.empty() ) {
      auto *made = M->Nr<SeriesFlow>("debug");
      for ( auto *s : around.late ) made->push_back(s);
      it = series->insert(std::next(it), switched(made));
    }
    if ( after ) it = series->insert(std::next(it), after);
    for ( auto *v : lose ) it = series->insert(std::next(it), lost(v));
  }

  // A statement that only names or packs values: `statement` does the same with their twins, where all of them hold
  // something; the targets' twins are as old as the oldest of them
  template <typename It>
  void mirror( SeriesFlow *series, It &it, Around &around, Value *statement, const std::vector<Var *> &targets,
               bool bumped ) {
    if ( !ageVar ) ageVar = newVar(M->getIntType(), "debug_age");
    Value *age = nullptr;
    for ( auto &reading : around.reads ) {
      auto *state = read(twinOf(reading.secure).state);
      if ( !age ) {
        age = state;
      } else {
        auto *oldest = mustHelper("oldest", {M->getIntType(), M->getIntType()});
        age = util::call(oldest, {age, state});
      }
    }
    if ( !age ) age = read(epochVar);
    auto *mirrored = M->Nr<SeriesFlow>("debug");
    mirrored->push_back(M->Nr<AssignInstr>(ageVar, age));
    mirrored->push_back(M->Nr<IfFlow>(intOp("__ge__", read(ageVar), M->getInt(0)), block({statement})));
    for ( auto *v : targets ) mirrored->push_back(M->Nr<AssignInstr>(twinOf(v).state, read(ageVar)));
    if ( bumped ) it = series->insert(std::next(it), bump());
    it = series->insert(std::next(it), switched(mirrored));
  }

  // A statement the debugger does not follow: what it may have changed is read again from the secure run later
  template <typename It> void forget( SeriesFlow *series, It &it, const Effects &fx ) {
    Around none;
    emit(series, it, none, false, fx.bump, both(fx.nested, fx.passed), nullptr);
  }

  // The same for an expression that is not a statement (a condition): where it is evaluated
  Value *forgetting( Value *v ) {
    auto fx = effects(v, false);
    auto lose = both(fx.nested, fx.passed);
    if ( !fx.bump && lose.empty() ) return nullptr;
    auto *value = newVar(v->getType(), "debug_value");
    auto *flow = M->Nr<SeriesFlow>("debug");
    flow->push_back(M->Nr<AssignInstr>(value, v));
    if ( fx.bump ) flow->push_back(bump());
    for ( auto *var : lose ) flow->push_back(lost(var));
    return M->Nr<FlowInstr>(flow, read(value));
  }

  // The names a tuple held in a compiler temporary is unpacked into by the statements from `from` on (`p, q = f()`)
  template <typename It> std::string unpackedInto( SeriesFlow *series, It from, Var *temporary ) {
    std::string names;
    for ( auto it = from; it != series->end(); ++it ) {
      auto *assign = cast<AssignInstr>(*it);
      auto *ext = assign ? cast<ExtractInstr>(assign->getRhs()) : nullptr;
      auto *source = ext ? asRead(ext->getVal()) : nullptr;
      if ( !source || source->getVar()->getId() != temporary->getId() ) break;
      auto name = userName(assign->getLhs());
      names += (names.empty() ? "" : ", ") + (name.empty() ? std::string("_") : name);
    }
    return names;
  }

  // secure = rhs. named: what the report calls the value, when it is not the variable's name.
  template <typename It>
  void instrumentAssign( SeriesFlow *series, It &it, AssignInstr *assign, const std::string &named = "" ) {
    auto *secure = assign->getLhs();
    auto *rhs = assign->getRhs();
    auto what = named.empty() ? describe(secure) : named;
    if ( named.empty() && userName(secure).empty() ) {
      auto names = unpackedInto(series, std::next(it), secure);
      if ( !names.empty() ) what = names;
    }
    // `del x`: x holds a new, empty value. Nothing is computed, so nothing is reported, and x's twin holds nothing usable
    // until x is given a value again.
    if ( named.empty() && emptied(assign) ) {
      it = series->insert(std::next(it), lost(secure));
      return;
    }

    auto label = site(assign, what);
    auto fx = effects(assign, true);
    std::string why;

    // It names or packs values that have twins: its twin does the same
    if ( projection(rhs) ) {
      Around around;
      auto *t = twin(assign, rhs, around, why);
      if ( t && around.plain() ) {
        auto &target = twinOf(secure, t->getType());
        if ( auto *value = fitted(t, target.value->getType(), why) ) {
          mirror(series, it, around, M->Nr<AssignInstr>(target.value, value), {secure}, fx.bump);
          return;
        }
      }
      why.clear();
    }

    // What goes into the value: something secure of this function (a plaintext version is looked for), or nothing
    // the debugger has a twin of: an input (an encryption, a protocol call on raw shares, a field of an object, a
    // global)
    bool input = false;
    if ( auto *root = rootVariable(rhs) )
      input = accessPath(rhs) && (root->isGlobal() || opaque(root->getType()));
    if ( auto *call = cast<CallInstr>(rhs); call && !input ) {
      bool anySecureArg = false;
      for ( auto *arg : *call ) anySecureArg |= usesSecure(arg);
      auto *callee = util::getFunc(call->getCallee());
      input = draws(callee) || (!anySecureArg && !buildsContainer(callee));
    }

    if ( !input ) {
      Around around;
      if ( auto *plain = twin(assign, rhs, around, why) ) {
        auto *tmp = newVar(plain->getType(), "debug_plain");
        auto *body = M->Nr<SeriesFlow>("debug_twin");
        body->push_back(M->Nr<AssignInstr>(tmp, plain));
        auto *after = readable(around.reads, why) ? frame(body, {{secure, read(tmp), label}}, why) : nullptr;
        if ( after ) {
          ++checked;
          emit(series, it, around, true, fx.bump, fx.nested, after);
          return;
        }
      }
    }

    // No plaintext version: the twin starts from the secure run, and so does, later, the twin of every variable the
    // statement may have changed
    Around none;
    auto &target = twinOf(secure);
    Value *start = nullptr;
    auto lose = fx.nested;
    if ( input ) {
      ++inputs;
      auto *f = mustHelper("entered", {mpc->getType(), M->getStringType(), secure->getType()});
      start = util::call(f, {mpcValue(), M->getString(label), read(secure)});
    } else {
      ++unchecked;
      if ( why.empty() ) why = "the debugger found no plaintext version";
      if ( logging() ) std::cerr << "  unchecked " << label << ": " << why << "\n";
      auto *f = mustHelper("source", {mpc->getType(), M->getStringType(), M->getStringType(), secure->getType()});
      start = util::call(f, {mpcValue(), M->getString(label), M->getString(why), read(secure)});
      for ( auto *v : fx.passed )
        if ( v->getId() != secure->getId() ) addUnique(lose, v);
    }
    emit(series, it, none, false, fx.bump, lose, switched(block({fromSecureRun(target, start), synced(target)})));
  }

  // A call made for its effect on secure values: x[i] = v, x += v, xs[i][j] = v, xs.append(v), f(mpc, x)
  template <typename It> void instrumentCall( SeriesFlow *series, It &it, CallInstr *call ) {
    if ( !usesSecure(call) ) return;
    auto *callee = util::getFunc(call->getCallee());
    auto name = callee ? callee->getUnmangledName() : std::string();
    bool list = callee && isListMethod(callee);

    // xs.append(f(...)), xs[i] = f(...): the value is computed and checked first, as a statement of its own
    if ( list && (name == "append" || name == Module::SETITEM_MAGIC_NAME) && call->numArgs() >= 2 ) {
      auto *value = call->back();
      bool rest = true;
      for ( auto *arg : *call )
        if ( arg != value ) rest = rest && (repeatable(arg) || projection(arg));
      if ( rest && local(rootVariable(call->front())) && isSecureContainer(value->getType()) && !repeatable(value) &&
           !projection(value) ) {
        auto *item = newVar(value->getType(), "debug_item");
        auto *assign = M->Nr<AssignInstr>(item, value);
        assign->setSrcInfo(call->getSrcInfo());
        auto spelled = spell(call, callee, describe(rootVariable(call->front())));
        call->replaceUsedValue(value, read(item));
        it = series->insert(it, assign);
        instrumentAssign(series, it, assign, spelled);
        ++it;   // the call itself
      }
    }

    auto fx = effects(call, true);
    // What the call changes: an operator in place and a list's method, the variable their receiver is (a part of);
    // any other call that may change what it is given, every secure variable it is given
    std::vector<Var *> changed;
    bool operatorInPlace = callee && inPlaceOperators.count(name);
    if ( (operatorInPlace || list) && call->numArgs() > 0 ) {
      auto *root = rootVariable(call->front());
      if ( local(root) ) changed.push_back(root);
    } else if ( !callee || changing(callee) ) {
      for ( auto *arg : *call ) {
        auto *root = rootVariable(arg);
        if ( local(root) ) addUnique(changed, root);
      }
    }
    if ( changed.empty() ) {
      if ( !fx.bump ) {
        forget(series, it, fx);   // it changes no secure value
        return;
      }
      // It may change a secure value it is given, but no secure variable of this function stands for that value (a
      // field of an object, a global, an expression): one line says it is not followed. Calls that reach secure values
      // through compiler temporaries alone are the compiler's own (a with block's __exit__): they stay without a line.
      std::vector<Value *> reached;
      if ( (operatorInPlace || list) && call->numArgs() > 0 )
        reached.push_back(call->front());
      else
        reached.assign(call->begin(), call->end());
      bool generated = false;
      for ( auto *arg : reached ) {
        if ( !hasSecureContainer(arg->getType()) ) continue;
        auto *root = rootVariable(arg);
        if ( !root || !userName(root).empty() ) {
          generated = false;
          break;
        }
        generated = true;
      }
      if ( generated ) {
        forget(series, it, fx);
        return;
      }
      ++unchecked;
      std::string why = "its secure arguments are not variables of this function";
      for ( auto *arg : reached ) {
        auto *root = hasSecureContainer(arg->getType()) ? rootVariable(arg) : nullptr;
        if ( root && root->isGlobal() ) {
          why = "it changes " + pathName(arg) + ", a global";
          break;
        }
        if ( root && opaque(root->getType()) ) {
          why = "it changes " + pathName(arg) + ", which the debugger keeps no plaintext copy of";
          break;
        }
      }
      auto path = (operatorInPlace || list) && call->numArgs() > 0 ? pathName(call->front()) : std::string();
      auto label = site(call, spell(call, callee, path));
      if ( logging() ) std::cerr << "  unchecked " << label << ": " << why << "\n";
      auto *skipped = mustHelper("skipped", {mpc->getType(), M->getStringType(), M->getStringType()});
      Around none;
      emit(series, it, none, false, fx.bump, both(fx.nested, fx.passed),
           switched(block({util::call(skipped, {mpcValue(), M->getString(label), M->getString(why)})})));
      return;
    }

    Around around;
    std::string why;
    Value *plain = nullptr;
    if ( callee )
      plain = twinCall(series, call, around, why);
    else
      why = "a call through a function value";

    if ( plain && packs(call) && around.plain() ) {
      // xs.append(x), xs[i] = x: the list of twins takes the twin; nothing is computed, so nothing is checked
      mirror(series, it, around, plain, changed, fx.bump);
      return;
    }

    auto lose = fx.nested;
    Value *after = nullptr;
    if ( plain ) {
      auto *body = M->Nr<SeriesFlow>("debug_twin");
      std::vector<Result> results;
      bool arithmetic =
        operatorInPlace && name != Module::SETITEM_MAGIC_NAME && name != "__delitem__" && asRead(call->front());
      if ( arithmetic ) {
        // x += v: what the operator gives is the variable's next value (a number is not changed in place)
        auto *tmp = newVar(plain->getType(), "debug_plain");
        body->push_back(M->Nr<AssignInstr>(tmp, plain));
        results.push_back({changed.front(), read(tmp), site(call, inPlace(call, callee, describe(changed.front())))});
      } else {
        body->push_back(plain);
        for ( auto *v : changed ) {
          // A twin that is a number cannot follow a change in place: it starts again from the secure run
          if ( operatorInPlace || list || !sharable(twinOf(v).value->getType()) )
            results.push_back({v, read(twinOf(v).value), site(call, inPlace(call, callee, describe(v)))});
          else
            addUnique(lose, v);
        }
      }
      if ( results.empty() ) {
        Around none;
        emit(series, it, none, false, fx.bump, lose, nullptr);
        return;
      }
      if ( readable(around.reads, why) ) after = frame(body, results, why);
    }
    if ( after ) {
      ++checked;
      emit(series, it, around, true, fx.bump, lose, after);
      return;
    }

    // One line for the statement; every secure variable it may have changed starts again from the secure run
    ++unchecked;
    auto label = site(call, spell(call, callee, changed.size() == 1 ? describe(changed.front()) : std::string()));
    if ( why.empty() ) why = "the debugger found no plaintext version";
    if ( logging() ) std::cerr << "  unchecked " << label << ": " << why << "\n";
    auto *skipped = mustHelper("skipped", {mpc->getType(), M->getStringType(), M->getStringType()});
    for ( auto *v : changed ) addUnique(lose, v);
    Around none;
    emit(series, it, none, false, fx.bump, lose,
         switched(block({util::call(skipped, {mpcValue(), M->getString(label), M->getString(why)})})));
  }

  // A loop or another flow whose statements the debugger does not follow (they run in parallel, or out of order)
  template <typename It> void unfollowed( SeriesFlow *series, It &it, Value *flow, const std::string &what ) {
    auto fx = effects(flow, false);
    Around none;
    Value *after = nullptr;
    if ( fx.bump || !fx.nested.empty() ) {
      ++unchecked;
      auto *skipped = mustHelper("skipped", {mpc->getType(), M->getStringType(), M->getStringType()});
      after = switched(block({util::call(
        skipped, {mpcValue(), M->getString(site(flow, "(" + what + ")")),
                  M->getString("the statements of " + what + " are not followed")})}));
    }
    std::vector<Var *> touched;
    mentioned(flow, touched);
    emit(series, it, none, false, fx.bump, both(touched, both(fx.nested, fx.passed)), after);
  }

  void countAssignments( Value *v, std::map<codon::ir::id_t, int> &count ) {
    if ( auto *assign = cast<AssignInstr>(v) ) {
      if ( !emptied(assign) ) ++count[assign->getLhs()->getId()];   // (`del x` gives x no plaintext value)
    } else if ( auto *call = cast<CallInstr>(v) ) {
      // x += y where the type updates in place: the variable takes another value as well
      auto *callee = util::getFunc(call->getCallee());
      auto *receiver = callee && call->numArgs() > 0 ? asRead(call->front()) : nullptr;
      auto name = callee ? callee->getUnmangledName() : std::string();
      if ( receiver && inPlaceOperators.count(name) && name != Module::SETITEM_MAGIC_NAME && name != "__delitem__" )
        count[receiver->getVar()->getId()] += 2;
    }
    for ( auto *u : v->getUsedValues() ) countAssignments(u, count);
  }

  void prepend( Flow *flow, const std::vector<Value *> &statements ) {
    auto *series = cast<SeriesFlow>(flow);
    if ( !series ) return;
    auto at = series->begin();
    for ( auto *s : statements ) at = std::next(series->insert(at, s));
  }

  // What a loop's head does before each round and after the last (the iterator moves on, the bounds are read)
  std::vector<Value *> afterHead( const Effects &fx ) {
    std::vector<Value *> statements;
    if ( fx.bump ) statements.push_back(bump());
    for ( auto *v : both(fx.nested, fx.passed) ) statements.push_back(lost(v));
    return statements;
  }

  void walk( Flow *flow ) {
    auto *series = cast<SeriesFlow>(flow);
    if ( !series ) return;
    for ( auto it = series->begin(); it != series->end(); ++it ) {
      Value *s = *it;
      // A statement that is a statement expression (a call whose keyword arguments are evaluated out of order):
      // its statements, then its value, are statements of this series
      while ( auto *wrapped = cast<FlowInstr>(s) ) {
        auto *inner = cast<SeriesFlow>(wrapped->getFlow());
        if ( !inner || asRead(s) ) break;
        std::vector<Value *> parts(inner->begin(), inner->end());
        parts.push_back(wrapped->getValue());
        it = series->erase(it);
        for ( auto part = parts.rbegin(); part != parts.rend(); ++part ) it = series->insert(it, *part);
        s = *it;
      }
      if ( auto *assign = cast<AssignInstr>(s) ) {
        if ( local(assign->getLhs()) ) {
          instrumentAssign(series, it, assign);
        } else {
          auto fx = effects(assign, true);
          Value *after = nullptr;
          if ( fx.bump && opaque(assign->getLhs()->getType()) ) {
            // An object with secure fields, made or changed by a call on secure values: one line says it is not
            // followed
            ++unchecked;
            auto *skipped = mustHelper("skipped", {mpc->getType(), M->getStringType(), M->getStringType()});
            after = switched(block({util::call(
              skipped, {mpcValue(), M->getString(site(assign, describe(assign->getLhs()))),
                        M->getString("its value is of a type the debugger keeps no plaintext copy of")})}));
          }
          Around none;
          emit(series, it, none, false, fx.bump, both(fx.nested, fx.passed), after);
        }
      } else if ( auto *call = cast<CallInstr>(s) ) {
        instrumentCall(series, it, call);
      } else if ( auto *ret = cast<ReturnInstr>(s) ) {
        auto *value = ret->getValue();
        if ( value && tracked(value->getType()) && !asRead(value) ) {
          // return <expr>  ->  tmp = <expr>; (its check); return tmp
          auto *tmp = newVar(value->getType(), "return");
          auto *assign = M->Nr<AssignInstr>(tmp, value);
          assign->setSrcInfo(ret->getSrcInfo());
          ret->setValue(read(tmp));
          it = series->insert(it, assign);
          instrumentAssign(series, it, assign, "return");
          ++it;   // the return itself
        }
      } else if ( auto *iff = cast<IfFlow>(s) ) {
        if ( auto *cond = forgetting(iff->getCond()) ) iff->setCond(cond);
        walk(iff->getTrueBranch());
        walk(iff->getFalseBranch());
      } else if ( auto *wh = cast<WhileFlow>(s) ) {
        if ( auto *cond = forgetting(wh->getCond()) ) wh->setCond(cond);
        walk(wh->getBody());
      } else if ( auto *fr = cast<ForFlow>(s) ) {
        if ( fr->isParallel() ) {
          unfollowed(series, it, fr, "a loop that runs in parallel");
          continue;
        }
        auto fx = effects(fr->getIter(), false);
        fx.bump = fx.bump || heldGenerator(fr->getIter());
        auto *var = fr->getVar();
        auto *body = cast<SeriesFlow>(fr->getBody());
        std::string names;
        if ( body && local(var) && userName(var).empty() ) names = unpackedInto(body, body->begin(), var);
        walk(fr->getBody());
        auto head = afterHead(fx);
        if ( local(var) ) {
          // The loop variable enters with every round
          ++inputs;
          auto &twin = twinOf(var);
          auto *f = mustHelper("entered", {mpc->getType(), M->getStringType(), var->getType()});
          auto label = site(fr, (names.empty() ? describe(var) : names) + " (loop variable)");
          head.push_back(switched(block(
            {fromSecureRun(twin, util::call(f, {mpcValue(), M->getString(label), read(var)})), synced(twin)})));
        }
        prepend(fr->getBody(), head);
        for ( auto *statement : afterHead(fx) ) it = series->insert(std::next(it), statement);
      } else if ( auto *ifr = cast<ImperativeForFlow>(s) ) {
        if ( ifr->isParallel() ) {
          unfollowed(series, it, ifr, "a loop that runs in parallel");
          continue;
        }
        auto fx = effects(ifr->getStart(), false);
        auto end = effects(ifr->getEnd(), false);
        fx.bump = fx.bump || end.bump;
        fx.nested = both(fx.nested, end.nested);
        fx.passed = both(fx.passed, end.passed);
        walk(ifr->getBody());
        prepend(ifr->getBody(), afterHead(fx));
        for ( auto *statement : afterHead(fx) ) it = series->insert(std::next(it), statement);
      } else if ( auto *tc = cast<TryCatchFlow>(s) ) {
        // A statement that raises may leave a secure value half changed and its twin as it was (the count of changes
        // goes up behind the statement, which the exception skips): in a handler, the twins of the variables the body
        // mentions start again from the secure run
        std::vector<Var *> touched;
        mentioned(tc->getBody(), touched);
        // An exception may bring the run to the finally block as well. Every try has one (empty when the source has
        // none), and a with block is a try whose finally block calls __exit__(): the twins start again there only
        // when the block reads secure values and the body, and the else block after it, did not run to their end
        // (then the variables either of them mentions)
        bool finallyReads = false;
        if ( auto *fin = cast<SeriesFlow>(tc->getFinally()) )
          for ( auto *statement : *fin ) finallyReads = finallyReads || usesSecure(statement);
        auto *body = cast<SeriesFlow>(tc->getBody());
        auto *orElse = cast<SeriesFlow>(tc->getElse());
        auto unfinishedTouched = touched;
        if ( orElse ) mentioned(orElse, unfinishedTouched);
        walk(tc->getBody());
        for ( auto &c : *tc ) {
          walk(c.getHandler());
          std::vector<Value *> restart = {bump()};
          for ( auto *v : touched ) restart.push_back(lost(v));
          prepend(c.getHandler(), restart);
        }
        walk(tc->getElse());
        walk(tc->getFinally());
        if ( finallyReads && body ) {
          auto *unfinished = newVar(M->getBoolType(), "debug_unfinished");
          prepend(body, {M->Nr<AssignInstr>(unfinished, M->getBool(true))});
          (orElse ? orElse : body)->push_back(M->Nr<AssignInstr>(unfinished, M->getBool(false)));
          auto *restart = M->Nr<SeriesFlow>("debug");
          restart->push_back(bump());
          for ( auto *v : unfinishedTouched ) restart->push_back(lost(v));
          prepend(tc->getFinally(), {M->Nr<IfFlow>(read(unfinished), restart)});
        }
      } else if ( auto *inner = cast<SeriesFlow>(s) ) {
        walk(inner);
      } else if ( isA<Flow>(s) ) {
        unfollowed(series, it, s, "a pipeline");
      } else if ( !isA<ReturnInstr>(s) && !isA<BreakInstr>(s) && !isA<ContinueInstr>(s) && !isA<ThrowInstr>(s) ) {
        forget(series, it, effects(s, true));
      }
    }
  }

public:
  void run() {
    auto *body = cast<SeriesFlow>(func->getBody());
    if ( !body ) return;
    std::map<codon::ir::id_t, int> assignments;
    countAssignments(body, assignments);
    for ( auto &[id, count] : assignments )
      if ( count > 1 ) reassigned.insert(id);

    std::vector<Var *> arguments;
    for ( auto it = func->arg_begin(); it != func->arg_end(); ++it )
      if ( local(*it) ) {
        twinOf(*it);   // an argument's twin starts from a reveal
        arguments.push_back(*it);
      }
    walk(body);

    // Where the function starts: whether its checks run in this call, no twin holds anything yet, and the
    // arguments' twins start from the secure run
    std::vector<Value *> entry;
    auto *entering = mustHelper("entering", {mpc->getType()});
    entry.push_back(M->Nr<AssignInstr>(onVar, util::call(entering, {mpcValue()})));
    entry.push_back(M->Nr<AssignInstr>(epochVar, M->getInt(0)));
    for ( auto *state : states ) entry.push_back(M->Nr<AssignInstr>(state, M->getInt(-1)));
    if ( !arguments.empty() ) {
      auto *entered = M->Nr<SeriesFlow>("debug");
      auto src = func->getSrcInfo();
      for ( auto *arg : arguments ) {
        auto label = fileName(src.file.str()) + ":" + std::to_string(src.line) + " " + func->getUnmangledName() +
                     ": " + describe(arg) + " (argument)";
        auto *f = mustHelper("entered", {mpc->getType(), M->getStringType(), arg->getType()});
        auto &twin = twinOf(arg);
        entered->push_back(fromSecureRun(twin, util::call(f, {mpcValue(), M->getString(label), read(arg)})));
        entered->push_back(synced(twin));
        ++inputs;
      }
      entry.push_back(switched(entered));
    }
    prepend(body, entry);
  }
};

Var *findMPC( BodiedFunc *f ) {
  for ( auto it = f->arg_begin(); it != f->arg_end(); ++it )
    if ( isMPCEnvType((*it)->getType()) ) return *it;
  return nullptr;
}

bool holdsSecure( BodiedFunc *f ) {
  for ( auto it = f->arg_begin(); it != f->arg_end(); ++it )
    if ( hasSecureContainer((*it)->getType()) ) return true;
  for ( auto *var : *f )
    if ( hasSecureContainer(var->getType()) ) return true;
  return false;
}

// For work on the pass itself (SEQURE_DEBUG_PASS_LOG): an instrumented body must stay a tree, since later passes move
// and replace its nodes. Reports to stderr every value node reached more than once and every null child.
void checkTree( BodiedFunc *f ) {
  auto kind = []( Value *v ) {
    int status = 0;
    char *name = abi::__cxa_demangle(typeid(*v).name(), nullptr, nullptr, &status);
    std::string result = status == 0 && name ? name : typeid(*v).name();
    std::free(name);
    return result;
  };
  std::map<codon::ir::id_t, int> seen;
  int shared = 0, nulls = 0;
  std::function<void( Value * )> visit = [&]( Value *v ) {
    if ( ++seen[v->getId()] > 1 ) {
      if ( seen[v->getId()] == 2 ) {
        ++shared;
        std::cerr << "  self-check " << f->getUnmangledName() << ": a " << kind(v) << " (id " << v->getId()
                  << ") is used in more than one place\n";
      }
      return;
    }
    for ( auto *u : v->getUsedValues() ) {
      if ( !u ) {
        ++nulls;
        std::cerr << "  self-check " << f->getUnmangledName() << ": a " << kind(v) << " (id " << v->getId()
                  << ") has a null child\n";
        continue;
      }
      visit(u);
    }
  };
  visit(f->getBody());
  std::cerr << "  self-check " << f->getUnmangledName() << ": " << seen.size() << " value nodes, " << shared
            << " used in more than one place, " << nulls << " null children\n";
}

// Whether this function was instrumented already; marks it otherwise
bool instrumentedBefore( BodiedFunc *f ) {
  auto *attributes = f->getAttribute<KeyValueAttribute>();
  if ( !attributes ) {
    f->setAttribute(std::make_unique<KeyValueAttribute>());
    attributes = f->getAttribute<KeyValueAttribute>();
  }
  if ( attributes->has(INSTRUMENTED) ) return true;
  attributes->attributes[INSTRUMENTED] = "";
  return false;
}

} // namespace

void Debugger::run( Module *M ) {
  std::vector<BodiedFunc *> targets;
  for ( auto *var : *M )
    if ( auto *f = cast<BodiedFunc>(var) )
      if ( hasDebugAttr(f) ) targets.push_back(f);
  if ( targets.empty() ) return;

  Shared shared(M);
  bool tried = false;
  for ( auto *f : targets ) {
    if ( instrumentedBefore(f) ) continue;
    if ( hasPolyOptAttr(f) || hasMatOptAttr(f) || hasCipherOptAttr(f) || hasEncOptAttr(f) )
      refuse(f, "the function is checked as written, so @debug does not combine with the optimization attributes "
                "(@mpc_poly_opt, @mhe_mat_opt, @mhe_cipher_opt, @mhe_enc_opt): debug the function without them");
    if ( !holdsSecure(f) ) continue;   // a plaintext realization: nothing to compare
    if ( f->isGenerator() ) refuse(f, "generators (functions that yield) are not followed");
    auto *mpc = findMPC(f);
    if ( !mpc )
      refuse(f, "the function must take the MPC environment (mpc) as an argument: the checks reveal through it");
    if ( !tried ) {
      tried = true;
      // The calls the pass inserts are in a module that the package brings in (from sequre import debug). A program
      // that takes the attribute from sequre.attributes has not loaded it.
      if ( !shared.findFunction(helperModules, "entering") ) {
        auto failure = importOnDemand(M, "sequre.debugger");
        if ( !failure.empty() )
          refuse(f, "the checks are in the module sequre.debugger, which this program does not load, and importing it "
                    "failed:" + failure);
        if ( !shared.findFunction(helperModules, "entering") )
          refuse(f, "the checks are in the module sequre.debugger, which this program does not load: take the "
                    "attribute from the package (from sequre import debug)");
      }
      if ( !shared.speculation.works() )
        refuse(f, "this build of the Sequre plugin cannot try out plaintext versions (its type-checking checkpoints "
                  "are not the compiler's): @debug is not available with it");
    }

    if ( logging() ) std::cerr << "@debug " << f->getUnmangledName() << " (" << f->getName().substr(0, 120) << ")\n";
    Instrumenter instrumenter(shared, f, mpc);
    instrumenter.run();
    ++shared.functions;
    if ( logging() ) {
      std::cerr << "  " << instrumenter.checked << " statements checked, " << instrumenter.unchecked << " not, "
                << instrumenter.inputs << " inputs\n";
      checkTree(f);
      if ( std::getenv("SEQURE_DEBUG_PASS_DUMP") ) {
        util::format(std::cerr, f);
        std::cerr << "\n";
      }
    }
  }
  if ( logging() )
    std::cerr << "@debug: " << shared.functions << " functions, " << shared.speculation.attempts
              << " realizations tried, " << shared.speculation.rolledBack << " rolled back\n";
  if ( !shared.functions ) return;

  // The program knows it is instrumented: instrumented() returns True (it guards the checks' switches and warning)
  for ( const auto *module : stateModules )
    if ( auto *f = cast<BodiedFunc>(M->getOrRealizeFunc("instrumented", {}, {}, module)) ) {
      auto *body = M->Nr<SeriesFlow>("body");
      body->push_back(M->Nr<ReturnInstr>(M->getBool(true)));
      f->setBody(body);
      break;
    }

  // Codon's lowering passes ran before this one (ir/sequre.cpp), and the functions realized here (the plaintext
  // versions of callees, the debugger's own calls) need them as well: a bare `raise` or a function that may end
  // without a return is otherwise never lowered. They leave what is lowered already as it is.
  codon::ir::transform::lowering::PipelineLowering().run(M);
  codon::ir::transform::lowering::ImperativeForFlowLowering().run(M);
  codon::ir::transform::lowering::MissingReturnLowering().run(M);
  codon::ir::transform::lowering::ThrowLowering().run(M);
  codon::ir::transform::lowering::AsyncForLowering().run(M);
  codon::ir::transform::lowering::AwaitLowering().run(M);
}

} // namespace sequre
