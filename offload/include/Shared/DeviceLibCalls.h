//===-------- DeviceLibCalls.h - Device library call wire format ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Wire format of the device library calls supported by the deviceLibCall
// interface. This interface allows libomptarget to forward calls to vendor
// device libraries (e.g. FFT libraries) to the plugin that manages the target
// device. On proxy plugins (e.g. the MPI proxy) the payloads below are what
// travels through the wire, so every structure must have a stable, fixed
// layout and only contain fixed-width fields.
//
// Device pointers inside the payloads are opaque values that must be valid on
// the process that ultimately executes the call.
//
//===----------------------------------------------------------------------===//

#ifndef _OMPTARGET_SHARED_DEVICE_LIB_CALLS_H_
#define _OMPTARGET_SHARED_DEVICE_LIB_CALLS_H_

#include <cstddef>
#include <cstdint>

/// Identifier of a device library accessible through the deviceLibCall
/// interface.
enum class DeviceLibIdTy : uint32_t {
  FFT = 0,
  BLAS = 1,
};

/// Identifiers of the FFT routines. The values are part of the wire format
/// and must never change.
enum class DeviceFFTCallTy : uint32_t {
  PLAN_MANY = 0, // Create a batched plan with explicit strides.
  EXEC_C2C = 1,  // Execute a complex-to-complex transform.
  DESTROY = 2,   // Destroy a plan.
};

/// Fixed part of the FFT PLAN_MANY payload. The header is followed by, in
/// this order:
///   - int32_t N[Rank]
///   - int32_t InEmbed[Rank], if HasInEmbed != 0
///   - int32_t OutEmbed[Rank], if HasOutEmbed != 0
struct DeviceFFTPlanManyHeaderTy {
  uint64_t ResultSize; ///< Size of the expected result (for validation).
  int32_t Rank;        ///< Dimensionality of the transform.
  int32_t Type;        ///< ompx_device_fft_type value.
  int32_t Batch;       ///< Number of transforms in the batch.
  int32_t IStride;     ///< Input element stride.
  int32_t IDist;       ///< Input batch distance.
  int32_t OStride;     ///< Output element stride.
  int32_t ODist;       ///< Output batch distance.
  uint32_t HasInEmbed; ///< Whether the input embedding array is present.
  uint32_t HasOutEmbed; ///< Whether the output embedding array is present.
};

/// Payload of the FFT EXEC_C2C call.
struct DeviceFFTExecC2CPayloadTy {
  uint64_t Plan;     ///< Opaque plan handle.
  void *In;          ///< Device pointer of the input buffer.
  void *Out;         ///< Device pointer of the output buffer.
  int32_t Direction; ///< OMPX_DEVICE_FFT_FORWARD or OMPX_DEVICE_FFT_INVERSE.
  uint32_t Reserved; ///< Padding, must be zero.
};

/// Payload of the FFT DESTROY call.
struct DeviceFFTDestroyPayloadTy {
  uint64_t Plan; ///< Opaque plan handle.
};

/// Size in bytes of the trailing arrays of a PLAN_MANY payload.
inline uint64_t
deviceFFTPlanManyPayloadSize(int32_t Rank, bool HasInEmbed, bool HasOutEmbed) {
  uint64_t Size = sizeof(DeviceFFTPlanManyHeaderTy) + sizeof(int32_t) * Rank;
  if (HasInEmbed)
    Size += sizeof(int32_t) * Rank;
  if (HasOutEmbed)
    Size += sizeof(int32_t) * Rank;
  return Size;
}

static_assert(sizeof(DeviceFFTPlanManyHeaderTy) == 48,
              "Unexpected DeviceFFTPlanManyHeaderTy layout");
static_assert(sizeof(DeviceFFTExecC2CPayloadTy) == 32,
              "Unexpected DeviceFFTExecC2CPayloadTy layout");
static_assert(sizeof(DeviceFFTDestroyPayloadTy) == 8,
              "Unexpected DeviceFFTDestroyPayloadTy layout");

/// Identifiers of the BLAS/LAPACK routines. The values are part of the wire
/// format and must never change. All the routines operate on single
/// precision (S) matrices in column-major order, mirroring the cuBLAS
/// legacy API.
enum class DeviceBlasCallTy : uint32_t {
  SPOTRF = 0, // Cholesky factorization (LAPACK, via cuSOLVER/hipSOLVER).
  STRSM = 1,  // Triangular solve.
  SSYRK = 2,  // Symmetric rank-k update.
  SGEMM = 3,  // General matrix-matrix product.
};

/// Payload of the BLAS SPOTRF call. The result buffer receives an int64_t
/// with the value of the LAPACK info flag (0 on success).
struct DeviceBlasSpotrfPayloadTy {
  void *A;      ///< Device pointer of the matrix, overwritten by the factor.
  int32_t Uplo; ///< OMPX_DEVICE_FILL_MODE_LOWER or OMPX_DEVICE_FILL_MODE_UPPER.
  int32_t N;    ///< Order of the matrix.
  int32_t Lda;  ///< Leading dimension of A.
  int32_t Reserved; ///< Padding, must be zero.
};

/// Payload of the BLAS STRSM call.
struct DeviceBlasStrsmPayloadTy {
  void *A;       ///< Device pointer of the triangular matrix.
  void *B;       ///< Device pointer of the right-hand side / solution.
  int32_t Side;  ///< OMPX_DEVICE_SIDE_LEFT or OMPX_DEVICE_SIDE_RIGHT.
  int32_t Uplo;  ///< OMPX_DEVICE_FILL_MODE_LOWER or OMPX_DEVICE_FILL_MODE_UPPER.
  int32_t Trans; ///< OMPX_DEVICE_OP_N, OMPX_DEVICE_OP_T or OMPX_DEVICE_OP_C.
  int32_t Diag;  ///< OMPX_DEVICE_DIAG_NON_UNIT or OMPX_DEVICE_DIAG_UNIT.
  int32_t M;     ///< Number of rows of B.
  int32_t N;     ///< Number of columns of B.
  int32_t Lda;   ///< Leading dimension of A.
  int32_t Ldb;   ///< Leading dimension of B.
  float Alpha;   ///< Scalar alpha.
  uint32_t Reserved; ///< Padding, must be zero.
};

/// Payload of the BLAS SSYRK call.
struct DeviceBlasSsyrkPayloadTy {
  void *A;      ///< Device pointer of the input matrix.
  void *C;      ///< Device pointer of the output matrix.
  int32_t Uplo; ///< OMPX_DEVICE_FILL_MODE_LOWER or OMPX_DEVICE_FILL_MODE_UPPER.
  int32_t Trans; ///< OMPX_DEVICE_OP_N, OMPX_DEVICE_OP_T or OMPX_DEVICE_OP_C.
  int32_t N;     ///< Order of the matrix C.
  int32_t K;     ///< Inner dimension.
  int32_t Lda;   ///< Leading dimension of A.
  int32_t Ldc;   ///< Leading dimension of C.
  float Alpha;   ///< Scalar alpha.
  float Beta;    ///< Scalar beta.
};

/// Payload of the BLAS SGEMM call.
struct DeviceBlasSgemmPayloadTy {
  void *A;       ///< Device pointer of the first factor.
  void *B;       ///< Device pointer of the second factor.
  void *C;       ///< Device pointer of the result.
  int32_t TransA; ///< OMPX_DEVICE_OP_N, OMPX_DEVICE_OP_T or OMPX_DEVICE_OP_C.
  int32_t TransB; ///< OMPX_DEVICE_OP_N, OMPX_DEVICE_OP_T or OMPX_DEVICE_OP_C.
  int32_t M;      ///< Number of rows of C.
  int32_t N;      ///< Number of columns of C.
  int32_t K;      ///< Inner dimension.
  int32_t Lda;    ///< Leading dimension of A.
  int32_t Ldb;    ///< Leading dimension of B.
  int32_t Ldc;    ///< Leading dimension of C.
  float Alpha;    ///< Scalar alpha.
  float Beta;     ///< Scalar beta.
};

static_assert(sizeof(DeviceBlasSpotrfPayloadTy) == 24,
              "Unexpected DeviceBlasSpotrfPayloadTy layout");
static_assert(sizeof(DeviceBlasStrsmPayloadTy) == 56,
              "Unexpected DeviceBlasStrsmPayloadTy layout");
static_assert(sizeof(DeviceBlasSsyrkPayloadTy) == 48,
              "Unexpected DeviceBlasSsyrkPayloadTy layout");
static_assert(sizeof(DeviceBlasSgemmPayloadTy) == 64,
              "Unexpected DeviceBlasSgemmPayloadTy layout");

#endif // _OMPTARGET_SHARED_DEVICE_LIB_CALLS_H_
