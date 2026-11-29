#pragma once

#include "codon/cir/cir.h"
#include "codon/cir/transform/pass.h"

namespace sequre {

// @debug: follows every statement of the function that computes a secure value with the same statement on plaintext
// copies of the secure variables and a comparison of the two results (debugger.cpp)
class Debugger : public codon::ir::transform::Pass {
public:
  static const std::string KEY;
  std::string getKey() const override { return KEY; }

  void run( codon::ir::Module * ) override;
};

} // namespace sequre
