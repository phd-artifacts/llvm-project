//===-------- DeviceFFT.h - Generic cuFFT-compatible FFT support ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Generic support for executing FFT operations requested through the
// deviceLibCall interface on top of a cuFFT-compatible vendor library, such as
// cuFFT itself or hipFFT. Plugins instantiate a DeviceFFTSupportTy with the
// candidate library sonames and the symbol prefix of their vendor runtime and
// forward DeviceFFTCallTy calls to it.
//
// The vendor library is loaded with dlopen on the first call so that plugins
// keep working on systems where the FFT library is not installed.
//
//===----------------------------------------------------------------------===//

#ifndef OPENMP_LIBOMPTARGET_PLUGINS_NEXTGEN_COMMON_DEVICEFFT_H
#define OPENMP_LIBOMPTARGET_PLUGINS_NEXTGEN_COMMON_DEVICEFFT_H

#include "Shared/DeviceLibCalls.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/DynamicLibrary.h"
#include "llvm/Support/Error.h"

#include <atomic>
#include <mutex>

namespace llvm {
namespace omp {
namespace target {
namespace plugin {

/// Native handle of a vendor FFT plan. cuFFT and hipFFT use integral handles
/// (32- or 64-bit) which are kept here zero-extended. The vendor entry points
/// are called through signatures taking uint64_t handles; this is safe for
/// integral handles on the supported ABIs and exact for pointer-typed ones.
using NativeFFTHandleTy = uint64_t;

/// Table of entry points of a cuFFT-compatible FFT library. The signatures
/// mirror the vendor ones, with opaque types replaced by native equivalents.
struct DeviceFFTSymbolsTy {
  /// cufftResult cufftPlanMany(cufftHandle *, int, const int *, const int *,
  ///                            int, int, const int *, int, int, cufftType,
  ///                            int)
  int (*PlanMany)(NativeFFTHandleTy *, int, const int *, const int *, int, int,
                  const int *, int, int, int, int) = nullptr;
  /// cufftResult cufftExecC2C(cufftHandle, cufftComplex *, cufftComplex *,
  ///                           int)
  int (*ExecC2C)(NativeFFTHandleTy, void *, void *, int) = nullptr;
  /// cufftResult cufftExecZ2Z(cufftHandle, cufftDoubleComplex *,
  ///                           cufftDoubleComplex *, int)
  int (*ExecZ2Z)(NativeFFTHandleTy, void *, void *, int) = nullptr;
  /// cufftResult cufftDestroy(cufftHandle)
  int (*Destroy)(NativeFFTHandleTy) = nullptr;
  /// cufftResult cufftSetStream(cufftHandle, cudaStream_t)
  int (*SetStream)(NativeFFTHandleTy, void *) = nullptr;
};

/// Per-device support for a cuFFT-compatible FFT library. Translates the
/// device library call payloads into vendor library calls and keeps the table
/// of created plans. The device using this object must have the proper
/// context current before calling \p call (e.g. via setContext()).
class DeviceFFTSupportTy {
public:
  /// Create the support object for a library that is not loaded yet. \p
  /// LibraryNames lists the candidate sonames tried in order on the first
  /// call. \p SymbolPrefix is the vendor symbol prefix (e.g. "cufft" or
  /// "hipfft"). If \p DeviceSyncLibraryNames is not empty, the first library
  /// of the list providing a device-wide synchronization entry point (e.g.
  /// hipDeviceSynchronize) has that entry point resolved and it is used to
  /// wait for executions on runtimes whose streams cannot be shared with the
  /// plugin (e.g. HIP on top of an HSA-based plugin).
  DeviceFFTSupportTy(ArrayRef<StringRef> LibraryNames, StringRef SymbolPrefix,
                     ArrayRef<StringRef> DeviceSyncLibraryNames = {});

  ~DeviceFFTSupportTy();

  /// Execute the FFT call described by \p CallId and its payload. \p Stream,
  /// when not null, is the opaque stream the execution should be enqueued on
  /// (only honored if the vendor library exposes a stream setter). The result
  /// buffer receives a uint64_t plan handle for PLAN_MANY.
  Error call(DeviceFFTCallTy CallId, const void *Payload, uint64_t PayloadSize,
             void *Result, uint64_t ResultSize, void *Stream);

private:
  /// Load the vendor libraries and resolve the symbols. Executed once.
  Error init();

  /// Candidate sonames of the vendor FFT library.
  SmallVector<StringRef> LibraryNames;
  /// Prefix of the vendor symbols (e.g. "cufft").
  StringRef SymbolPrefix;
  /// Candidate sonames of a library providing a device synchronization entry
  /// point, if the vendor library streams cannot be shared with the plugin.
  SmallVector<StringRef> DeviceSyncLibraryNames;

  /// Resolved symbols.
  DeviceFFTSymbolsTy Symbols;
  /// Device-wide synchronization entry point, if requested and resolved.
  int (*DeviceSynchronize)() = nullptr;

  /// Loaded vendor FFT library.
  sys::DynamicLibrary FFTLibrary;
  /// Loaded library providing the device synchronization entry point.
  sys::DynamicLibrary DeviceSyncLibrary;

  /// Entry of a plan created through this interface.
  struct PlanEntryTy {
    NativeFFTHandleTy NativeHandle;
    bool IsDoublePrecision;
  };

  /// Guards the plan table and the lazy initialization.
  std::mutex Mutex;
  /// Plans created through this interface, keyed by the opaque handle.
  DenseMap<uint64_t, PlanEntryTy> Plans;
  /// Source of the opaque handles, unique per process.
  static std::atomic<uint64_t> NextHandle;

  /// Whether the libraries were already loaded.
  bool Initialized = false;
};

} // namespace plugin
} // namespace target
} // namespace omp
} // namespace llvm

#endif // OPENMP_LIBOMPTARGET_PLUGINS_NEXTGEN_COMMON_DEVICEFFT_H
