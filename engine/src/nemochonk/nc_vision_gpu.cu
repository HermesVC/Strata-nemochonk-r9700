// engine/src/nemochonk/nc_vision_gpu.cu - FP32 GPU operations for the Mistral vision encoder.
#include "nc_vision_gpu.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <new>
#include <string>
#include <vector>

namespace strata::nemochonk {
namespace {

__global__ void nc_v_weight_kernel(const uint16_t* src, float* dst, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    union Bits { uint32_t u; float f; } bits;
    bits.u = static_cast<uint32_t>(src[i]) << 16;
    dst[i] = bits.f;
}

__global__ void nc_v_rmsnorm_kernel(float* dst, const float* src, const float* w, int dim) {
    __shared__ float red[256];
    __shared__ float inverse;
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    float sum = 0.0f;
    for (int c = tid; c < dim; c += blockDim.x) {
        const float v = src[static_cast<size_t>(row) * dim + c];
        sum += v * v;
    }
    red[tid] = sum;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (int i = 0; i < 256; ++i) total += red[i];
        inverse = 1.0f / sqrtf(total / dim + 1e-5f);
    }
    __syncthreads();
    for (int c = tid; c < dim; c += blockDim.x) {
        const size_t at = static_cast<size_t>(row) * dim + c;
        dst[at] = src[at] * inverse * w[c];
    }
}

__global__ void nc_v_rotate_kernel(float* x, const float* cos, const float* sin,
                                   int rows, int heads, int hd) {
    const int half = hd / 2;
    const int64_t total = static_cast<int64_t>(rows) * heads * half;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int row = static_cast<int>(i / (heads * half));
    const int rem = static_cast<int>(i % (heads * half));
    const int head = rem / half, pair = rem % half;
    const size_t at = (static_cast<size_t>(row) * heads + head) * hd + 2 * pair;
    const float a = x[at], b = x[at + 1];
    const float c = cos[static_cast<size_t>(row) * half + pair];
    const float s = sin[static_cast<size_t>(row) * half + pair];
    x[at] = a * c - b * s;
    x[at + 1] = a * s + b * c;
}

__global__ void nc_v_attention_softmax_kernel(float* scores, int N) {
    __shared__ float red[256];
    __shared__ float maximum, sum;
    const int local = blockIdx.x;
    const int tid = threadIdx.x;
    float* score_row = scores + static_cast<size_t>(local) * N;
    red[tid] = __int_as_float(0xff800000);
    for (int key = tid; key < N; key += blockDim.x) {
        red[tid] = fmaxf(red[tid], score_row[key]);
    }
    __syncthreads();
    if (tid == 0) {
        float m = red[0];
        for (int i = 1; i < 256; ++i) m = fmaxf(m, red[i]);
        maximum = m;
    }
    __syncthreads();
    red[tid] = 0.0f;
    for (int key = tid; key < N; key += blockDim.x) {
        const float e = expf(score_row[key] - maximum);
        score_row[key] = e;
        red[tid] += e;
    }
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (int i = 0; i < 256; ++i) total += red[i];
        sum = total;
    }
    __syncthreads();
    for (int key = tid; key < N; key += blockDim.x) score_row[key] /= sum;
}

__global__ void nc_v_silu_kernel(float* gate, const float* up, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    const float sigmoid = g >= 0.0f ? 1.0f / (1.0f + expf(-g)) : expf(g) / (1.0f + expf(g));
    gate[i] = g * sigmoid * up[i];
}

__global__ void nc_v_gelu_kernel(float* x, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    x[i] = 0.5f * v * (1.0f + tanhf(sqrtf(2.0f / 3.14159265358979323846f) *
                                      (v + 0.044715f * v * v * v)));
}

bool nc_v_check(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

void nc_v_destructor_check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) std::fprintf(stderr, "[nc] %s: %s\n", what, cudaGetErrorString(e));
}

class NcGpuVisionOps final : public NcVisionOps {
public:
    NcGpuVisionOps(int device, const NcVisionLease& lease, std::string& err) : device_(device), lease_(lease) {
        if (!nc_v_check(cudaSetDevice(device_), "vision cudaSetDevice", err)) return;
        if (lease_.base) {
            stream_ = lease_.stream;
            handle_ = lease_.blas;
            if (cublasSetStream(handle_, stream_) != CUBLAS_STATUS_SUCCESS) {
                err = "vision cublasSetStream failed";
                return;
            }
            ok_ = true;
            return;
        }
        if (!nc_v_check(cudaStreamCreate(&stream_), "vision cudaStreamCreate", err)) return;
        if (cublasCreate(&handle_) != CUBLAS_STATUS_SUCCESS) {
            err = "vision cublasCreate failed";
            return;
        }
        if (cublasSetStream(handle_, stream_) != CUBLAS_STATUS_SUCCESS) {
            err = "vision cublasSetStream failed";
            return;
        }
        ok_ = true;
    }

    ~NcGpuVisionOps() override {
        nc_v_destructor_check(cudaSetDevice(device_), "vision destructor cudaSetDevice");
        if (stream_) nc_v_destructor_check(cudaStreamSynchronize(stream_), "vision destructor sync");
        if (lease_.base) return;   // the owner's memory, stream and handle
        if (handle_) {
            const cublasStatus_t status = cublasDestroy(handle_);
            if (status != CUBLAS_STATUS_SUCCESS) std::fprintf(stderr, "[nc] vision destructor cublasDestroy failed\n");
        }
        if (stream_) nc_v_destructor_check(cudaStreamDestroy(stream_), "vision destructor stream destroy");
        for (float* p : allocations_) nc_v_destructor_check(cudaFree(p), "vision destructor free");
    }

    bool ok() const { return ok_; }

    float* alloc(size_t floats, std::string& err) override {
        if (floats == 0) {
            err = "invalid GPU vision allocation size";
            return nullptr;
        }
        if (lease_.base) {
            if (floats > room()) {
                err = "the borrowed card memory is too small for the picture";
                return nullptr;
            }
            float* p = reinterpret_cast<float*>(lease_.base + lease_used_);
            lease_used_ += (floats * sizeof(float) + kAlign - 1) / kAlign * kAlign;
            return p;
        }
        try {
            allocations_.push_back(nullptr);
        } catch (const std::bad_alloc&) {
            err = "GPU vision allocation tracking failed";
            return nullptr;
        }
        float* p = nullptr;
        if (!nc_v_check(cudaMalloc(reinterpret_cast<void**>(&p), floats * sizeof(float)),
                        "vision cudaMalloc", err)) {
            allocations_.pop_back();
            return nullptr;
        }
        allocations_.back() = p;
        return p;
    }

    size_t room() const override {
        if (!lease_.base) return NcVisionOps::room();
        const size_t used = lease_used_ + kBuffers * kAlign;   // what aligning the buffers can cost
        return lease_.bytes > used ? (lease_.bytes - used) / sizeof(float) : 0;
    }

    bool upload(float* dst, const float* src, size_t n, std::string& err) override {
        if ((!dst && n) || (!src && n)) {
            err = "null GPU vision upload";
            return false;
        }
        if (!nc_v_check(cudaStreamSynchronize(stream_), "vision upload sync", err)) return false;
        return nc_v_check(cudaMemcpy(dst, src, n * sizeof(float), cudaMemcpyHostToDevice),
                          "vision upload", err);
    }

    bool download(float* dst, const float* src, size_t n, std::string& err) override {
        if ((!dst && n) || (!src && n)) {
            err = "null GPU vision download";
            return false;
        }
        if (!nc_v_check(cudaStreamSynchronize(stream_), "vision download sync", err)) return false;
        return nc_v_check(cudaMemcpy(dst, src, n * sizeof(float), cudaMemcpyDeviceToHost),
                          "vision download", err);
    }

    bool weight(float* dst, float* staging, const uint16_t* bf16, size_t n, std::string& err) override {
        if (n && (!dst || !staging || !bf16)) {
            err = "invalid GPU vision weight";
            return false;
        }
        if (n == 0) return true;
        uint16_t* raw = reinterpret_cast<uint16_t*>(staging);
        if (!nc_v_check(cudaMemcpy(raw, bf16, n * sizeof(uint16_t), cudaMemcpyHostToDevice), "vision weight upload", err)) return false;
        nc_v_weight_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream_>>>(raw, dst, static_cast<int64_t>(n));
        return nc_v_check(cudaGetLastError(), "vision weight launch", err) &&
               nc_v_check(cudaStreamSynchronize(stream_), "vision weight sync", err);
    }

    bool rmsnorm(float* dst, const float* src, const float* w, int rows, int dim, std::string& err) override {
        if (rows < 0 || dim <= 0 || (rows && (!dst || !src || !w))) {
            err = "invalid GPU RMSNorm arguments";
            return false;
        }
        if (rows == 0) return true;
        nc_v_rmsnorm_kernel<<<static_cast<unsigned>(rows), 256, 0, stream_>>>(dst, src, w, dim);
        return nc_v_check(cudaGetLastError(), "vision RMSNorm launch", err) &&
               nc_v_check(cudaStreamSynchronize(stream_), "vision RMSNorm sync", err);
    }

    bool linear(float* dst, const float* src, const float* w, int rows, int in, int out, bool add,
                std::string& err) override {
        if (rows < 0 || in <= 0 || out <= 0 || (rows && (!dst || !src || !w))) {
            err = "invalid GPU linear arguments";
            return false;
        }
        if (rows == 0) return true;
        const float alpha = 1.0f, beta = add ? 1.0f : 0.0f;
        const cublasStatus_t status = cublasGemmEx(
            handle_, CUBLAS_OP_T, CUBLAS_OP_N, out, rows, in, &alpha,
            w, CUDA_R_32F, in, src, CUDA_R_32F, in, &beta,
            dst, CUDA_R_32F, out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (status != CUBLAS_STATUS_SUCCESS) {
            err = "vision cublasGemmEx failed";
            return false;
        }
        return nc_v_check(cudaStreamSynchronize(stream_), "vision GEMM sync", err);
    }

    bool rotate(float* x, const float* cos, const float* sin, int rows, int heads, int hd,
                std::string& err) override {
        if (rows < 0 || heads <= 0 || hd <= 0 || hd % 2 || (rows && (!x || !cos || !sin))) {
            err = "invalid GPU rotary arguments";
            return false;
        }
        const int64_t total = static_cast<int64_t>(rows) * heads * (hd / 2);
        if (total == 0) return true;
        const int64_t blocks = total / 256 + (total % 256 != 0);
        nc_v_rotate_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream_>>>(x, cos, sin, rows, heads, hd);
        return nc_v_check(cudaGetLastError(), "vision rotary launch", err) &&
               nc_v_check(cudaStreamSynchronize(stream_), "vision rotary sync", err);
    }

    bool attention(float* out, const float* q, const float* k, const float* v, int row0, int nrows,
                   int N, int heads, int hd, float* scores, std::string& err) override {
        if (row0 < 0 || nrows < 0 || N <= 0 || row0 + nrows > N || heads <= 0 || hd <= 0 ||
            (nrows && (!out || !q || !k || !v || !scores))) {
            err = "invalid GPU attention arguments";
            return false;
        }
        if (nrows == 0) return true;
        const int stride = heads * hd;
        const float one = 1.0f, zero = 0.0f;
        const float scale = 1.0f / sqrtf(static_cast<float>(hd));
        for (int head = 0; head < heads; ++head) {
            const float* q_block = q + static_cast<size_t>(row0) * stride + head * hd;
            const float* k_head = k + head * hd;
            const float* v_head = v + head * hd;
            float* out_head = out + static_cast<size_t>(row0) * stride + head * hd;
            cublasStatus_t status = cublasGemmEx(
                handle_, CUBLAS_OP_T, CUBLAS_OP_N, N, nrows, hd, &scale,
                k_head, CUDA_R_32F, stride, q_block, CUDA_R_32F, stride, &zero,
                scores, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (status != CUBLAS_STATUS_SUCCESS) {
                err = "vision attention scores GEMM failed";
                return false;
            }
            nc_v_attention_softmax_kernel<<<static_cast<unsigned>(nrows), 256, 0, stream_>>>(scores, N);
            if (!nc_v_check(cudaGetLastError(), "vision attention softmax launch", err)) return false;
            status = cublasGemmEx(
                handle_, CUBLAS_OP_N, CUBLAS_OP_N, hd, nrows, N, &one,
                v_head, CUDA_R_32F, stride, scores, CUDA_R_32F, N, &zero,
                out_head, CUDA_R_32F, stride, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (status != CUBLAS_STATUS_SUCCESS) {
                err = "vision attention output GEMM failed";
                return false;
            }
        }
        return nc_v_check(cudaStreamSynchronize(stream_), "vision attention sync", err);
    }

    bool silu_mul(float* gate, const float* up, size_t n, std::string& err) override {
        if (n && (!gate || !up)) {
            err = "null GPU SiLU arguments";
            return false;
        }
        if (n == 0) return true;
        const int64_t blocks = static_cast<int64_t>(n) / 256 + (static_cast<int64_t>(n) % 256 != 0);
        nc_v_silu_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream_>>>(
            gate, up, static_cast<int64_t>(n));
        return nc_v_check(cudaGetLastError(), "vision SiLU launch", err) &&
               nc_v_check(cudaStreamSynchronize(stream_), "vision SiLU sync", err);
    }

    bool gelu_tanh(float* x, size_t n, std::string& err) override {
        if (n && !x) {
            err = "null GPU GELU arguments";
            return false;
        }
        if (n == 0) return true;
        const int64_t blocks = static_cast<int64_t>(n) / 256 + (static_cast<int64_t>(n) % 256 != 0);
        nc_v_gelu_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream_>>>(x, static_cast<int64_t>(n));
        return nc_v_check(cudaGetLastError(), "vision GELU launch", err) &&
               nc_v_check(cudaStreamSynchronize(stream_), "vision GELU sync", err);
    }

private:
    int device_ = -1;
    cudaStream_t stream_ = nullptr;
    cublasHandle_t handle_ = nullptr;
    bool ok_ = false;
    static constexpr size_t kAlign = 256, kBuffers = 32;
    NcVisionLease lease_;
    size_t lease_used_ = 0;
    std::vector<float*> allocations_;
};

}  // namespace

std::unique_ptr<NcVisionOps> nc_make_gpu_vision_ops(int device, std::string& err, const NcVisionLease& lease) {
    try {
        auto ops = std::make_unique<NcGpuVisionOps>(device, lease, err);
        if (!ops->ok()) return nullptr;
        err.clear();
        return ops;
    } catch (const std::bad_alloc&) {
        err = "GPU vision operation allocation failed";
        return nullptr;
    }
}

bool nc_warm_vision_blas(const NcVisionLease& lease, std::string& err) {
    // the products of a full-HD picture (6820 patches), all inside kNcVisionWarmBytes
    constexpr int H = 2048, F = 6144, N = 6820, block = 2048, head = 128;
    struct Product { decltype(CUBLAS_OP_T) a; int m, n, k, lda, ldb, ldc; };
    const Product products[] = {
        {CUBLAS_OP_T, H, N, H, H, H, H}, {CUBLAS_OP_T, F, 1024, H, H, H, F}, {CUBLAS_OP_T, H, 1024, F, F, F, H},   // query / key / value, feed-forward
        {CUBLAS_OP_T, N, block, head, H, H, N}, {CUBLAS_OP_N, head, block, N, H, N, H},                           // attention scores, output
    };
    if (lease.bytes < kNcVisionWarmBytes || cublasSetStream(lease.blas, lease.stream) != CUBLAS_STATUS_SUCCESS) {
        err = "vision warm-up: no memory or stream";
        return false;
    }
    if (!nc_v_check(cudaMemset(lease.base, 0, kNcVisionWarmBytes), "vision warm-up", err)) return false;
    const float one = 1.0f, zero = 0.0f;
    float* a = reinterpret_cast<float*>(lease.base);
    float* b = a + (64u << 20) / sizeof(float);
    float* c = b + (64u << 20) / sizeof(float);
    for (const Product& p : products) {
        if (cublasGemmEx(lease.blas, p.a, CUBLAS_OP_N, p.m, p.n, p.k, &one, a, CUDA_R_32F, p.lda, b, CUDA_R_32F, p.ldb, &zero, c, CUDA_R_32F, p.ldc,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
            err = "vision warm-up GEMM failed";
            return false;
        }
    }
    return nc_v_check(cudaStreamSynchronize(lease.stream), "vision warm-up sync", err);
}

}  // namespace strata::nemochonk
