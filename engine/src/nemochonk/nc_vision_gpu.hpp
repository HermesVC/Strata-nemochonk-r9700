// engine/src/nemochonk/nc_vision_gpu.hpp - GPU implementation of the vision operation interface.
#pragma once

#include "nc_vision_encoder.hpp"

#include <memory>
#include <string>

namespace strata::nemochonk {

std::unique_ptr<NcVisionOps> nc_make_gpu_vision_ops(int device, std::string& err);

}  // namespace strata::nemochonk
