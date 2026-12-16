//===-- DeviceBlas.cpp - Generic cuBLAS-compatible BLAS/LAPACK support ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "DeviceBlas.h"

#include "OffloadError.h"
#include "PluginInterface.h"
#include "Shared/Debug.h"
#include "ompx_device_blas.h"

#include "llvm/Support/DynamicLibrary.h"
#include "llvm/Support/Error.h"

#include <cinttypes>

using namespace llvm;
using namespace llvm::omp::target::plugin;

namespace {

/// hipMemcpyKind value selecting a device-to-host copy.
constexpr int HipMemcpyDeviceToHost = 2;

/// Resolved hipMemcpy, used by the MemcpyDtoH shim below.
int (*HipMemcpy)(void *, const void *, uint64_t, int) = nullptr;

/// Shim adapting hipMemcpy to the runtime MemcpyDtoH signature.
int hipMemcpyDtoHShim(void *Dst, uint64_t Src, uint64_t Size) {
  return HipMemcpy(Dst, reinterpret_cast<const void *>(Src), Size,
                   HipMemcpyDeviceToHost);
}

/// Resolve \p SymbolName prefixed by \p SymbolPrefix in \p Library. Returns
/// null if the symbol is not found.
void *resolveSymbol(sys::DynamicLibrary &Library, StringRef SymbolPrefix,
                    StringRef SymbolName) {
  SmallString<64> FullName(SymbolPrefix);
  FullName.append(SymbolName);
  return Library.getAddressOfSymbol(FullName.c_str());
}

/// Resolve the first of \p SymbolNames (prefixed) found in \p Library.
void *resolveFirstSymbol(sys::DynamicLibrary &Library, StringRef SymbolPrefix,
                         ArrayRef<const char *> SymbolNames) {
  for (const char *SymbolName : SymbolNames)
    if (void *Addr = resolveSymbol(Library, SymbolPrefix, SymbolName))
      return Addr;
  return nullptr;
}

/// Load the first library of \p CandidateNames that can be dlopen'ed.
Error loadLibrary(ArrayRef<StringRef> CandidateNames, const char *Description,
                  sys::DynamicLibrary &Library) {
  std::string ErrorMessage;
  for (StringRef Name : CandidateNames) {
    std::string NameStr = Name.str();
    Library = sys::DynamicLibrary::getPermanentLibrary(NameStr.c_str(),
                                                       &ErrorMessage);
    if (Library.isValid())
      return Error::success();
    DP("Failed to load %s library %s: %s\n", Description, NameStr.c_str(),
       ErrorMessage.c_str());
  }

  std::string Names;
  for (StringRef Name : CandidateNames) {
    if (!Names.empty())
      Names += ", ";
    Names += Name;
  }
  return Plugin::error(
      error::ErrorCode::UNSUPPORTED,
      "failed to load %s library (tried: %s)", Description, Names.c_str());
}

/// hipBLAS and hipSOLVER number their enums from 111 (operation), 121
/// (fill mode), 131 (diagonal) and 141 (side); the wire format and cuBLAS
/// number them from 0. Translate for HIP, pass through for CUDA.
int vendorOp(DeviceBlasRuntimeTy Runtime, int Op) {
  return Runtime == DeviceBlasRuntimeTy::HIP ? 111 + Op : Op;
}
int vendorFill(DeviceBlasRuntimeTy Runtime, int Uplo) {
  // HIP: UPPER = 121, LOWER = 122; wire: LOWER = 0, UPPER = 1.
  if (Runtime != DeviceBlasRuntimeTy::HIP)
    return Uplo;
  return Uplo == OMPX_DEVICE_FILL_MODE_UPPER ? 121 : 122;
}
int vendorDiag(DeviceBlasRuntimeTy Runtime, int Diag) {
  return Runtime == DeviceBlasRuntimeTy::HIP ? 131 + Diag : Diag;
}
int vendorSide(DeviceBlasRuntimeTy Runtime, int Side) {
  return Runtime == DeviceBlasRuntimeTy::HIP ? 141 + Side : Side;
}

} // anonymous namespace

DeviceBlasSupportTy::DeviceBlasSupportTy(
    ArrayRef<StringRef> BlasLibraryNames, StringRef BlasSymbolPrefix,
    ArrayRef<StringRef> SolverLibraryNames, StringRef SolverSymbolPrefix,
    ArrayRef<StringRef> RuntimeLibraryNames, DeviceBlasRuntimeTy Runtime)
    : BlasLibraryNames(BlasLibraryNames), BlasSymbolPrefix(BlasSymbolPrefix),
      SolverLibraryNames(SolverLibraryNames),
      SolverSymbolPrefix(SolverSymbolPrefix),
      RuntimeLibraryNames(RuntimeLibraryNames), Runtime(Runtime) {}

DeviceBlasSupportTy::~DeviceBlasSupportTy() {
  // Release the workspaces that were not resized away. Failures are silently
  // ignored since this is a best-effort cleanup during teardown.
  if (RuntimeSymbols.Free) {
    std::lock_guard<std::mutex> Lock(Mutex);
    for (auto &Workspace : Workspaces)
      if (Workspace.second.Ptr)
        RuntimeSymbols.Free(
            reinterpret_cast<uint64_t>(Workspace.second.Ptr));
    Workspaces.clear();
  }
}

Error DeviceBlasSupportTy::init() {
  std::lock_guard<std::mutex> Lock(Mutex);
  if (Initialized)
    return Plugin::success();

  if (auto Err = loadLibrary(BlasLibraryNames, "BLAS", BlasLibrary))
    return Err;
  if (auto Err = loadLibrary(SolverLibraryNames, "LAPACK", SolverLibrary))
    return Err;
  if (auto Err = loadLibrary(RuntimeLibraryNames, "vendor runtime",
                             RuntimeLibrary))
    return Err;

  BlasSymbols.Create = reinterpret_cast<decltype(BlasSymbols.Create)>(
      resolveFirstSymbol(BlasLibrary, BlasSymbolPrefix, {"Create_v2", "Create"}));
  BlasSymbols.SetStream =
      reinterpret_cast<decltype(BlasSymbols.SetStream)>(resolveFirstSymbol(
          BlasLibrary, BlasSymbolPrefix, {"SetStream_v2", "SetStream"}));
  // The legacy LP64 entry points live in the *_v2 symbols. Plain names such
  // as cublasSgemm may resolve to the new CUDA 13 preview API, which has a
  // different argument order, and must only be used as a fallback.
  BlasSymbols.Sgemm = reinterpret_cast<decltype(BlasSymbols.Sgemm)>(
      resolveFirstSymbol(BlasLibrary, BlasSymbolPrefix, {"Sgemm_v2", "Sgemm"}));
  BlasSymbols.Ssyrk = reinterpret_cast<decltype(BlasSymbols.Ssyrk)>(
      resolveFirstSymbol(BlasLibrary, BlasSymbolPrefix, {"Ssyrk_v2", "Ssyrk"}));
  BlasSymbols.Strsm = reinterpret_cast<decltype(BlasSymbols.Strsm)>(
      resolveFirstSymbol(BlasLibrary, BlasSymbolPrefix, {"Strsm_v2", "Strsm"}));

  SolverSymbols.Create = reinterpret_cast<decltype(SolverSymbols.Create)>(
      resolveSymbol(SolverLibrary, SolverSymbolPrefix, "Create"));
  SolverSymbols.SetStream =
      reinterpret_cast<decltype(SolverSymbols.SetStream)>(resolveSymbol(
          SolverLibrary, SolverSymbolPrefix, "SetStream"));
  SolverSymbols.SpotrfBufferSize = reinterpret_cast<
      decltype(SolverSymbols.SpotrfBufferSize)>(
      resolveSymbol(SolverLibrary, SolverSymbolPrefix, "Spotrf_bufferSize"));
  SolverSymbols.Spotrf = reinterpret_cast<decltype(SolverSymbols.Spotrf)>(
      resolveSymbol(SolverLibrary, SolverSymbolPrefix, "Spotrf"));

  if (!BlasSymbols.Create || !BlasSymbols.Sgemm || !BlasSymbols.Ssyrk ||
      !BlasSymbols.Strsm || !SolverSymbols.Create ||
      !SolverSymbols.SpotrfBufferSize || !SolverSymbols.Spotrf)
    return Plugin::error(
        error::ErrorCode::UNSUPPORTED,
        "vendor libraries do not provide the required %s*/%s* entry points",
        BlasSymbolPrefix.str().c_str(), SolverSymbolPrefix.str().c_str());

  if (Runtime == DeviceBlasRuntimeTy::CUDA) {
    RuntimeSymbols.Malloc = reinterpret_cast<decltype(RuntimeSymbols.Malloc)>(
        RuntimeLibrary.getAddressOfSymbol("cuMemAlloc_v2"));
    RuntimeSymbols.Free = reinterpret_cast<decltype(RuntimeSymbols.Free)>(
        RuntimeLibrary.getAddressOfSymbol("cuMemFree_v2"));
    RuntimeSymbols.MemcpyDtoH =
        reinterpret_cast<decltype(RuntimeSymbols.MemcpyDtoH)>(
            RuntimeLibrary.getAddressOfSymbol("cuMemcpyDtoH_v2"));
    RuntimeSymbols.StreamSync =
        reinterpret_cast<decltype(RuntimeSymbols.StreamSync)>(
            RuntimeLibrary.getAddressOfSymbol("cuStreamSynchronize"));
  } else {
    RuntimeSymbols.Malloc = reinterpret_cast<decltype(RuntimeSymbols.Malloc)>(
        RuntimeLibrary.getAddressOfSymbol("hipMalloc"));
    RuntimeSymbols.Free = reinterpret_cast<decltype(RuntimeSymbols.Free)>(
        RuntimeLibrary.getAddressOfSymbol("hipFree"));
    HipMemcpy =
        reinterpret_cast<decltype(HipMemcpy)>(
            RuntimeLibrary.getAddressOfSymbol("hipMemcpy"));
    RuntimeSymbols.MemcpyDtoH = &hipMemcpyDtoHShim;
    RuntimeSymbols.DeviceSync = reinterpret_cast<int (*)()>(
        RuntimeLibrary.getAddressOfSymbol("hipDeviceSynchronize"));
  }

  if (!RuntimeSymbols.Malloc || !RuntimeSymbols.Free ||
      !RuntimeSymbols.MemcpyDtoH)
    return Plugin::error(error::ErrorCode::UNSUPPORTED,
                         "vendor runtime does not provide the required "
                         "device memory entry points");

  // The device context of the calling thread must be valid: the CUDA plugin
  // sets it before dispatching the call, the HIP runtime initializes the
  // current device on demand.
  if (int Rc = BlasSymbols.Create(&BlasHandle))
    return Plugin::error(error::ErrorCode::UNKNOWN, "error in %sCreate: %d",
                         BlasSymbolPrefix.str().c_str(), Rc);
  if (int Rc = SolverSymbols.Create(&SolverHandle))
    return Plugin::error(error::ErrorCode::UNKNOWN, "error in %sCreate: %d",
                         SolverSymbolPrefix.str().c_str(), Rc);

  Initialized = true;
  return Plugin::success();
}

Error DeviceBlasSupportTy::workspace(void *Stream, uint64_t Bytes,
                                     void *&Ptr) {
  // Called with the mutex held.
  auto &Entry = Workspaces[Stream];
  if (Entry.Bytes >= Bytes) {
    // Reuse the pooled buffer; the caller needs its address either way.
    Ptr = Entry.Ptr;
    return Plugin::success();
  }

  if (Entry.Ptr)
    RuntimeSymbols.Free(reinterpret_cast<uint64_t>(Entry.Ptr));

  uint64_t DevPtr = 0;
  if (int Rc = RuntimeSymbols.Malloc(&DevPtr, Bytes))
    return Plugin::error(error::ErrorCode::UNKNOWN,
                         "error allocating BLAS workspace: %d", Rc);

  Entry.Ptr = reinterpret_cast<void *>(DevPtr);
  Entry.Bytes = Bytes;
  Ptr = Entry.Ptr;
  return Plugin::success();
}

Error DeviceBlasSupportTy::call(DeviceBlasCallTy CallId, const void *Payload,
                                uint64_t PayloadSize, void *Result,
                                uint64_t ResultSize, void *Stream) {
  if (auto Err = init())
    return Err;

  // Enqueue the executions on the stream of the async info so that they are
  // ordered with respect to the other device operations.
  std::lock_guard<std::mutex> Lock(Mutex);

  if (BlasSymbols.SetStream)
    if (int Rc = BlasSymbols.SetStream(BlasHandle, Stream))
      return Plugin::error(error::ErrorCode::UNKNOWN,
                           "error in %sSetStream: %d",
                           BlasSymbolPrefix.str().c_str(), Rc);

  auto Sync = [&]() -> Error {
    // On CUDA synchronize the stream (synchronizing the legacy default stream
    // covers the whole device); on HIP, whose streams cannot be shared with
    // HSA-based plugins, wait device-wide.
    if (RuntimeSymbols.StreamSync) {
      if (int Rc = RuntimeSymbols.StreamSync(Stream))
        return Plugin::error(error::ErrorCode::UNKNOWN,
                             "error waiting for BLAS execution: %d", Rc);
    } else if (RuntimeSymbols.DeviceSync) {
      if (int Rc = RuntimeSymbols.DeviceSync())
        return Plugin::error(error::ErrorCode::UNKNOWN,
                             "error waiting for BLAS execution: %d", Rc);
    }
    return Plugin::success();
  };

  switch (CallId) {
  case DeviceBlasCallTy::SPOTRF: {
    if (!Payload || PayloadSize != sizeof(DeviceBlasSpotrfPayloadTy))
      return Plugin::error(error::ErrorCode::INVALID_ARGUMENT,
                           "invalid BLAS SPOTRF payload size %" PRIu64,
                           PayloadSize);
    if (!Result || ResultSize != sizeof(int64_t))
      return Plugin::error(error::ErrorCode::INVALID_ARGUMENT,
                           "invalid BLAS SPOTRF result buffer");
    if (SolverSymbols.SetStream)
      if (int Rc = SolverSymbols.SetStream(SolverHandle, Stream))
        return Plugin::error(error::ErrorCode::UNKNOWN,
                             "error in %sSetStream: %d",
                             SolverSymbolPrefix.str().c_str(), Rc);

    const auto &P = *reinterpret_cast<const DeviceBlasSpotrfPayloadTy *>(Payload);
    if (P.Uplo != OMPX_DEVICE_FILL_MODE_LOWER &&
        P.Uplo != OMPX_DEVICE_FILL_MODE_UPPER)
      return Plugin::error(error::ErrorCode::INVALID_ARGUMENT,
                           "invalid BLAS fill mode %d", P.Uplo);
    if (P.N < 1 || P.Lda < P.N)
      return Plugin::error(error::ErrorCode::INVALID_ARGUMENT,
                           "invalid BLAS SPOTRF dimensions (N=%d, lda=%d)",
                           P.N, P.Lda);

    int Lwork = 0;
    if (int Rc = SolverSymbols.SpotrfBufferSize(
            SolverHandle, vendorFill(Runtime, P.Uplo), P.N, P.A, P.Lda,
            &Lwork))
      return Plugin::error(error::ErrorCode::UNKNOWN,
                           "error in %sSpotrf_bufferSize: %d",
                           SolverSymbolPrefix.str().c_str(), Rc);

    void *Workspace = nullptr;
    if (Lwork > 0)
      if (auto Err = workspace(Stream, uint64_t(Lwork) * sizeof(float),
                               Workspace))
        return Err;

    uint64_t InfoDev = 0;
    if (int Rc = RuntimeSymbols.Malloc(&InfoDev, sizeof(int32_t)))
      return Plugin::error(error::ErrorCode::UNKNOWN,
                           "error allocating LAPACK info: %d", Rc);

    int Rc = SolverSymbols.Spotrf(SolverHandle, vendorFill(Runtime, P.Uplo),
                                  P.N, P.A, P.Lda,
                                  Workspace, Lwork,
                                  reinterpret_cast<int *>(InfoDev));
    if (Rc != 0) {
      RuntimeSymbols.Free(InfoDev);
      return Plugin::error(error::ErrorCode::UNKNOWN,
                           "error in %sSpotrf: %d",
                           SolverSymbolPrefix.str().c_str(), Rc);
    }

    if (auto Err = Sync()) {
      RuntimeSymbols.Free(InfoDev);
      return Err;
    }

    int32_t Info = -1;
    if ((Rc = RuntimeSymbols.MemcpyDtoH(&Info, InfoDev, sizeof(Info)))) {
      RuntimeSymbols.Free(InfoDev);
      return Plugin::error(error::ErrorCode::UNKNOWN,
                           "error retrieving LAPACK info: %d", Rc);
    }
    RuntimeSymbols.Free(InfoDev);

    *reinterpret_cast<int64_t *>(Result) = Info;
    return Plugin::success();
  }

  case DeviceBlasCallTy::STRSM: {
    if (!Payload || PayloadSize != sizeof(DeviceBlasStrsmPayloadTy))
      return Plugin::error(error::ErrorCode::INVALID_ARGUMENT,
                           "invalid BLAS STRSM payload size %" PRIu64,
                           PayloadSize);
    if (ResultSize != 0)
      return Plugin::error(error::ErrorCode::INVALID_ARGUMENT,
                           "invalid BLAS STRSM result buffer");

    const auto &P = *reinterpret_cast<const DeviceBlasStrsmPayloadTy *>(Payload);
    if (P.Side != OMPX_DEVICE_SIDE_LEFT && P.Side != OMPX_DEVICE_SIDE_RIGHT)
      return Plugin::error(error::ErrorCode::INVALID_ARGUMENT,
                           "invalid BLAS side %d", P.Side);
    if (P.Uplo != OMPX_DEVICE_FILL_MODE_LOWER &&
        P.Uplo != OMPX_DEVICE_FILL_MODE_UPPER)
      return Plugin::error(error::ErrorCode::INVALID_ARGUMENT,
                           "invalid BLAS fill mode %d", P.Uplo);
    if (P.M < 1 || P.N < 1)
      return Plugin::error(error::ErrorCode::INVALID_ARGUMENT,
                           "invalid BLAS STRSM dimensions (M=%d, N=%d)", P.M,
                           P.N);

    int Rc = BlasSymbols.Strsm(
        BlasHandle, vendorSide(Runtime, P.Side), vendorFill(Runtime, P.Uplo),
        vendorOp(Runtime, P.Trans), vendorDiag(Runtime, P.Diag), P.M, P.N, &P.Alpha, P.A, P.Lda, P.B, P.Ldb);
    if (Rc != 0)
      return Plugin::error(error::ErrorCode::UNKNOWN, "error in %sStrsm: %d",
                           BlasSymbolPrefix.str().c_str(), Rc);
    return Sync();
  }

  case DeviceBlasCallTy::SSYRK: {
    if (!Payload || PayloadSize != sizeof(DeviceBlasSsyrkPayloadTy))
      return Plugin::error(error::ErrorCode::INVALID_ARGUMENT,
                           "invalid BLAS SSYRK payload size %" PRIu64,
                           PayloadSize);
    if (ResultSize != 0)
      return Plugin::error(error::ErrorCode::INVALID_ARGUMENT,
                           "invalid BLAS SSYRK result buffer");

    const auto &P = *reinterpret_cast<const DeviceBlasSsyrkPayloadTy *>(Payload);
    if (P.Uplo != OMPX_DEVICE_FILL_MODE_LOWER &&
        P.Uplo != OMPX_DEVICE_FILL_MODE_UPPER)
      return Plugin::error(error::ErrorCode::INVALID_ARGUMENT,
                           "invalid BLAS fill mode %d", P.Uplo);
    if (P.N < 1 || P.K < 1)
      return Plugin::error(error::ErrorCode::INVALID_ARGUMENT,
                           "invalid BLAS SSYRK dimensions (N=%d, K=%d)", P.N,
                           P.K);

    int Rc = BlasSymbols.Ssyrk(BlasHandle, vendorFill(Runtime, P.Uplo),
                               vendorOp(Runtime, P.Trans), P.N, P.K, &P.Alpha,
                               P.A, P.Lda, &P.Beta, P.C, P.Ldc);
    if (Rc != 0)
      return Plugin::error(error::ErrorCode::UNKNOWN, "error in %sSsyrk: %d",
                           BlasSymbolPrefix.str().c_str(), Rc);
    return Sync();
  }

  case DeviceBlasCallTy::SGEMM: {
    if (!Payload || PayloadSize != sizeof(DeviceBlasSgemmPayloadTy))
      return Plugin::error(error::ErrorCode::INVALID_ARGUMENT,
                           "invalid BLAS SGEMM payload size %" PRIu64,
                           PayloadSize);
    if (ResultSize != 0)
      return Plugin::error(error::ErrorCode::INVALID_ARGUMENT,
                           "invalid BLAS SGEMM result buffer");

    const auto &P = *reinterpret_cast<const DeviceBlasSgemmPayloadTy *>(Payload);
    if (P.M < 1 || P.N < 1 || P.K < 1)
      return Plugin::error(error::ErrorCode::INVALID_ARGUMENT,
                           "invalid BLAS SGEMM dimensions (M=%d, N=%d, K=%d)",
                           P.M, P.N, P.K);

    int Rc = BlasSymbols.Sgemm(BlasHandle, vendorOp(Runtime, P.TransA),
                               vendorOp(Runtime, P.TransB), P.M, P.N, P.K,
                               &P.Alpha, P.A, P.Lda, P.B, P.Ldb, &P.Beta, P.C,
                               P.Ldc);
    if (Rc != 0)
      return Plugin::error(error::ErrorCode::UNKNOWN, "error in %sSgemm: %d",
                           BlasSymbolPrefix.str().c_str(), Rc);
    return Sync();
  }
  }

  return Plugin::error(error::ErrorCode::UNSUPPORTED,
                       "unknown BLAS call %u", unsigned(CallId));
}
