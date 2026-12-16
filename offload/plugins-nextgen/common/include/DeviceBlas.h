//===-- DeviceBlas.h - Generic cuBLAS-compatible BLAS/LAPACK support ------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Generic support for executing BLAS/LAPACK operations requested through the
// deviceLibCall interface on top of a cuBLAS-compatible vendor library, such
// as cuBLAS/cuSOLVER or hipBLAS/hipSOLVER. Plugins instantiate a
// DeviceBlasSupportTy with the candidate library sonames and the symbol
// prefixes of their vendor runtime and forward DeviceBlasCallTy calls to it.
//
// The vendor libraries are loaded with dlopen on the first call so that
// plugins keep working on systems where they are not installed.
//
//===----------------------------------------------------------------------===//

#ifndef OPENMP_LIBOMPTARGET_PLUGINS_NEXTGEN_COMMON_DEVICEBLAS_H
#define OPENMP_LIBOMPTARGET_PLUGINS_NEXTGEN_COMMON_DEVICEBLAS_H

#include "Shared/DeviceLibCalls.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/DynamicLibrary.h"
#include "llvm/Support/Error.h"

#include <mutex>

namespace llvm {
namespace omp {
namespace target {
namespace plugin {

/// Vendor family of the runtime providing the device memory and
/// synchronization entry points used by the BLAS support.
enum class DeviceBlasRuntimeTy : uint8_t {
  CUDA, ///< CUDA driver API (cuMemAlloc, cuMemcpyDtoH, cuStreamSynchronize).
  HIP,  ///< HIP runtime API (hipMalloc, hipMemcpy, hipDeviceSynchronize).
};

/// Table of entry points of a cuBLAS-compatible BLAS library. The signatures
/// mirror the legacy cuBLAS entry points, with opaque types replaced by
/// native equivalents.
struct DeviceBlasSymbolsTy {
  /// cublasStatus_t cublasCreate_v2(cublasHandle_t *)
  int (*Create)(void **) = nullptr;
  /// cublasStatus_t cublasSetStream_v2(cublasHandle_t, cudaStream_t)
  int (*SetStream)(void *, void *) = nullptr;
  /// cublasStatus_t cublasSgemm(cublasHandle_t, transa, transb, m, n, k,
  ///                             alpha, A, lda, B, ldb, beta, C, ldc)
  int (*Sgemm)(void *, int, int, int, int, int, const float *, const void *,
               int, const void *, int, const float *, void *, int) = nullptr;
  /// cublasStatus_t cublasSsyrk(cublasHandle_t, uplo, trans, n, k, alpha,
  ///                             A, lda, beta, C, ldc)
  int (*Ssyrk)(void *, int, int, int, int, const float *, const void *, int,
               const float *, void *, int) = nullptr;
  /// cublasStatus_t cublasStrsm(cublasHandle_t, side, uplo, transa, diag, m,
  ///                             n, alpha, A, lda, B, ldb)
  int (*Strsm)(void *, int, int, int, int, int, int, const float *,
               const void *, int, void *, int) = nullptr;
};

/// Table of entry points of a cuSOLVER-compatible LAPACK library.
struct DeviceSolverSymbolsTy {
  /// cusolverStatus_t cusolverDnCreate(cusolverDnHandle_t *)
  int (*Create)(void **) = nullptr;
  /// cusolverStatus_t cusolverDnSetStream(cusolverDnHandle_t, cudaStream_t)
  int (*SetStream)(void *, void *) = nullptr;
  /// cusolverStatus_t cusolverDnSpotrf_bufferSize(cusolverDnHandle_t, uplo, n,
  ///                                              float *A, int lda, int *)
  int (*SpotrfBufferSize)(void *, int, int, void *, int, int *) = nullptr;
  /// cusolverStatus_t cusolverDnSpotrf(cusolverDnHandle_t, uplo, n, float *A,
  ///                                   int lda, float *work, int lwork,
  ///                                   int *devInfo)
  int (*Spotrf)(void *, int, int, void *, int, void *, int, int *) = nullptr;
};

/// Table of device memory and synchronization entry points of the vendor
/// runtime. Device pointers use uint64_t, which is ABI-compatible with
/// CUdeviceptr and void * on all supported ABIs.
struct DeviceRuntimeSymbolsTy {
  /// cudaError/cuResult allocating \p Size bytes of device memory.
  int (*Malloc)(uint64_t *, uint64_t) = nullptr;
  /// Freeing device memory.
  int (*Free)(uint64_t) = nullptr;
  /// Synchronous device-to-host copy.
  int (*MemcpyDtoH)(void *, uint64_t, uint64_t) = nullptr;
  /// Synchronizing with a stream (CUDA), used to complete enqueued
  /// computations before returning from synchronous calls. Null for HIP,
  /// where the device-wide entry point is used instead.
  int (*StreamSync)(void *) = nullptr;
  /// Device-wide synchronization (HIP), null when not needed.
  int (*DeviceSync)() = nullptr;
};

/// Per-device support for cuBLAS-compatible BLAS and cuSOLVER-compatible
/// LAPACK calls. Translates the device library call payloads into vendor
/// library calls. The device using this object must have the proper context
/// current before calling \p call (e.g. via setContext()).
class DeviceBlasSupportTy {
public:
  /// Create the support object for vendor libraries that are not loaded yet.
  /// \p BlasLibraryNames / \p BlasSymbolPrefix select the BLAS library (e.g.
  /// libcublas / "cublas"), \p SolverLibraryNames / \p SolverSymbolPrefix the
  /// LAPACK library (e.g. libcusolver / "cusolverDn", hipSOLVER uses
  /// "hipsolver"), and \p RuntimeLibraryNames / \p Runtime the vendor
  /// runtime providing device memory management (e.g. libcuda or
  /// libamdhip64).
  DeviceBlasSupportTy(ArrayRef<StringRef> BlasLibraryNames,
                      StringRef BlasSymbolPrefix,
                      ArrayRef<StringRef> SolverLibraryNames,
                      StringRef SolverSymbolPrefix,
                      ArrayRef<StringRef> RuntimeLibraryNames,
                      DeviceBlasRuntimeTy Runtime);

  ~DeviceBlasSupportTy();

  /// Execute the BLAS/LAPACK call described by \p CallId and its payload.
  /// \p Stream, when not null, is the opaque stream the execution is
  /// enqueued on (only honored if the vendor libraries expose stream
  /// setters). \p Result receives an int64_t LAPACK info flag for SPOTRF.
  /// The call does not return before the execution has completed on the
  /// device, which keeps the synchronous semantics of the interface.
  Error call(DeviceBlasCallTy CallId, const void *Payload,
             uint64_t PayloadSize, void *Result, uint64_t ResultSize,
             void *Stream);

private:
  /// Load the vendor libraries, resolve the symbols and create the vendor
  /// handles. Executed once.
  Error init();

  /// Return a device workspace of at least \p Bytes, reused across calls on
  /// the same \p Stream.
  Error workspace(void *Stream, uint64_t Bytes, void *&Ptr);

  /// Candidate sonames of the BLAS library.
  SmallVector<StringRef> BlasLibraryNames;
  /// Prefix of the BLAS symbols (e.g. "cublas").
  StringRef BlasSymbolPrefix;
  /// Candidate sonames of the LAPACK library.
  SmallVector<StringRef> SolverLibraryNames;
  /// Prefix of the LAPACK symbols (e.g. "cusolverDn").
  StringRef SolverSymbolPrefix;
  /// Candidate sonames of the vendor runtime.
  SmallVector<StringRef> RuntimeLibraryNames;
  /// Vendor family of the runtime.
  DeviceBlasRuntimeTy Runtime;

  /// Resolved symbols.
  DeviceBlasSymbolsTy BlasSymbols;
  DeviceSolverSymbolsTy SolverSymbols;
  DeviceRuntimeSymbolsTy RuntimeSymbols;

  /// Loaded vendor libraries.
  sys::DynamicLibrary BlasLibrary;
  sys::DynamicLibrary SolverLibrary;
  sys::DynamicLibrary RuntimeLibrary;

  /// Vendor handles, created on the first call.
  void *BlasHandle = nullptr;
  void *SolverHandle = nullptr;

  /// Device workspace reused across calls, keyed by stream.
  struct WorkspaceEntryTy {
    void *Ptr = nullptr;
    uint64_t Bytes = 0;
  };

  /// Guards the lazy initialization, the handles and the workspace pool.
  std::mutex Mutex;
  DenseMap<void *, WorkspaceEntryTy> Workspaces;

  /// Whether the libraries were already loaded.
  bool Initialized = false;
};

} // namespace plugin
} // namespace target
} // namespace omp
} // namespace llvm

#endif // OPENMP_LIBOMPTARGET_PLUGINS_NEXTGEN_COMMON_DEVICEBLAS_H
