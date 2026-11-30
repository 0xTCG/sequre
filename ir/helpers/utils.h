#pragma once

namespace sequre {

using namespace codon::ir;

// IR internal
std::pair<std::vector<Value *>, std::vector<Type *>> getTypedArgs( CallInstr *, int skip = 0 );
bool isUnaryInstr( CallInstr * );
bool isBinaryInstr( CallInstr * );

// Attribute checks
bool hasSequreAttr( Func * );
bool hasPolyOptAttr( Func * );
bool hasCipherOptAttr( Func * );
bool hasEncOptAttr( Func * );
bool hasMatmulReorderOptAttr ( Func * ); 
bool hasMatOptAttr( Func * );
bool hasDebugAttr( Func * );

// Secure types helpers
bool hasCKKSPlaintext( Type * );
bool hasCKKSCiphertext( Type * );

bool isCKKSPlaintext( Type * );
bool isCKKSCiphertext( Type * );
bool isSharetensor( Type * );
bool isCiphertensor( Type * );
bool isMPP( Type * );
bool isMPA( Type * );
bool isMPU( Type * );
bool isMP( Type * );
bool isSecureContainer( Type * );
bool hasSecureContainerName( const std::string & );
bool hasSecureContainer( Type * );
bool isMPCEnvType( Type * );
bool isMPC( Value * );

// Stops the compilation with an error at a source position
[[noreturn]] void compilationErrorAt( const codon::SrcInfo &, const std::string & );
// The class of Sequre's internal methods (sequre.types.internal.Internal), or nullptr where it is not loaded
Type *getSequreInternalType( Module * );
// Imports a module of Sequre's stdlib from a pass into a program that has not loaded it (sequre.types.internal,
// sequre.debugger), and initializes what the import loads behind the program's last top-level import. Returns the
// compiler's messages where the import fails, else an empty string
std::string importOnDemand( Module *, const std::string &module );

Type *getTupleType( int, Type *, Module * );
Type *getTupleType( std::vector<Value *>, Module * );
Func        *getOrRealizeSequreInternalMethod(
                Module *, std::string const &,
                std::vector<Type *>,
                std::vector<Generic> );
Func        *getOrRealizeSequreOptimizationHelper(
                Module *M, std::string const &,
                std::vector<Type *>,
                std::vector<Generic> );
// Stops the compilation where an optimization attribute needs a helper of optimization.ir that cannot be realized
[[noreturn]] void missingOptimizationHelper( const Func *, const std::string &attribute, const std::string &helper );

bool   isCallOfName( const Value *, const std::string & );
Value *findCallByName ( Value *, const std::string &, std::set<Value *> );
void   visitAllNodes( Value *, std::set<Value *> & );

// BET helpers
std::string const getOperation( CallInstr * );

// Secure calls
CallInstr *revealCall( Var *, VarValue * );

} // namespace sequre
