// engine/src/nemochonk/nc_vision_gpu.hpp - GPU implementation of the vision operation interface.
#pragma once

#include "nc_vision_encoder.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <memory>
#include <string>

namespace strata::nemochonk {

// Memory, stream and BLAS handle the operations borrow from an owner that does not use them meanwhile (base null: they make their own).
// The engine lends its staging area: AMD's runtime on Windows keeps freed device memory for the process, so own buffers of up to 1 GB per
// picture would stay taken after the first one.
struct NcVisionLease {
    uint8_t* base = nullptr;
    size_t bytes = 0;
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
};

std::unique_ptr<NcVisionOps> nc_make_gpu_vision_ops(int device, std::string& err, const NcVisionLease& lease = {});

// Loads the BLAS kernels the encoder uses, with the card still empty: the first large product of a process takes seconds, and kernels loaded onto a
// full card can end up in system memory, which makes every picture of that run 2-3 times slower.
inline constexpr size_t kNcVisionWarmBytes = 192ull << 20;
bool nc_warm_vision_blas(const NcVisionLease& lease, std::string& err);

}  // namespace strata::nemochonk
