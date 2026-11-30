#pragma once

#include "codon/cir/cir.h"
#include "codon/cir/transform/pass.h"

namespace sequre {

class ExpressivenessTransformations : public codon::ir::transform::OperatorPass {
  const std::string KEY = "sequre-expressiveness-transformation";
  std::string getKey() const override { return KEY; }

  void run( codon::ir::Module * ) override;
  void handle( codon::ir::CallInstr * ) override;
  
  void enableSecurity( codon::ir::CallInstr * );

  // Loads sequre.types.internal, which the rewrites call, where some call needs it and the program has not (M-IR-15)
  void loadSequreInternal( codon::ir::Module * );
  // While loadSequreInternal looks for a call to rewrite: no rewrite, the function of the first one found noted
  bool looking = false;
  const codon::ir::Func *rewrites = nullptr;
};

} // namespace sequre
