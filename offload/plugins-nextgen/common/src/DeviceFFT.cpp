//===-------- DeviceFFT.cpp - Generic cuFFT-compatible FFT support --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "DeviceFFT.h"

#include "OffloadError.h"
#include "PluginInterface.h"
#include "Shared/Debug.h"
#include "ompx_device_fft.h"

#include "llvm/Support/DynamicLibrary.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/Format.h"

#include <cinttypes>

using namespace llvm;
using namespace llvm::omp::target::plugin;

std::atomic<uint64_t> DeviceFFTSupportTy::NextHandle{1};

namespace {

/// Transform type values used by cuFFT and mirrored by hipFFT (cufftType).
enum NativeFFTTypeTy : int {
  NATIVE_FFT_R2C = 0x2a,
  NATIVE_FFT_C2R = 0x2b,
  NATIVE_FFT_C2C = 0x29,
  NATIVE_FFT_D2Z = 0x2c,
  NATIVE_FFT_Z2D = 0x2d,
  NATIVE_FFT_Z2Z = 0x2e,
};

/// Resolve the symbol \p SymbolName prefixed by \p SymbolPrefix in \p Library.
/// Returns null if the symbol is not found.
static void *resolveSymbol(sys::DynamicLibrary &Library, StringRef SymbolPrefix,
                           StringRef SymbolName) {
  SmallString<64> FullName(SymbolPrefix);
  FullName.append(SymbolName);
  return Library.getAddressOfSymbol(FullName.c_str());
}

/// Load the first library of \p CandidateNames that can be dlopen'ed.
static Error loadLibrary(ArrayRef<StringRef> CandidateNames,
                         const char *Description, sys::DynamicLibrary &Library,
                         bool &Found) {
  std::string ErrorMessage;
  for (StringRef Name : CandidateNames) {
    std::string NameStr = Name.str();
    Library = sys::DynamicLibrary::getPermanentLibrary(NameStr.c_str(),
                                                       &ErrorMessage);
    if (Library.isValid()) {
      Found = true;
      return Error::success();
    }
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

} // anonymous namespace

DeviceFFTSupportTy::DeviceFFTSupportTy(ArrayRef<StringRef> LibraryNames,
                                       StringRef SymbolPrefix,
                                       ArrayRef<StringRef> DeviceSyncLibraryNames)
    : LibraryNames(LibraryNames), SymbolPrefix(SymbolPrefix),
      DeviceSyncLibraryNames(DeviceSyncLibraryNames) {}

DeviceFFTSupportTy::~DeviceFFTSupportTy() {
  // Destroy any plan that was not destroyed by the application. Failures are
  // silently ignored since this is a best-effort cleanup during teardown.
  if (Symbols.Destroy) {
    std::lock_guard<std::mutex> Lock(Mutex);
    for (auto &Plan : Plans)
      Symbols.Destroy(Plan.second.NativeHandle);
    Plans.clear();
  }
}

Error DeviceFFTSupportTy::init() {
  std::lock_guard<std::mutex> Lock(Mutex);
  if (Initialized)
    return Plugin::success();

  bool Found = false;
  if (auto Err = loadLibrary(LibraryNames, "FFT", FFTLibrary, Found))
    return Err;

  Symbols.PlanMany = reinterpret_cast<decltype(Symbols.PlanMany)>(
      resolveSymbol(FFTLibrary, SymbolPrefix, "PlanMany"));
  Symbols.ExecC2C = reinterpret_cast<decltype(Symbols.ExecC2C)>(
      resolveSymbol(FFTLibrary, SymbolPrefix, "ExecC2C"));
  Symbols.ExecZ2Z = reinterpret_cast<decltype(Symbols.ExecZ2Z)>(
      resolveSymbol(FFTLibrary, SymbolPrefix, "ExecZ2Z"));
  Symbols.Destroy = reinterpret_cast<decltype(Symbols.Destroy)>(
      resolveSymbol(FFTLibrary, SymbolPrefix, "Destroy"));
  Symbols.SetStream = reinterpret_cast<decltype(Symbols.SetStream)>(
      resolveSymbol(FFTLibrary, SymbolPrefix, "SetStream"));

  if (!Symbols.PlanMany || !Symbols.ExecC2C || !Symbols.ExecZ2Z ||
      !Symbols.Destroy) {
    return Plugin::error(
        error::ErrorCode::UNSUPPORTED,
        "FFT library does not provide the required %s* entry points",
        SymbolPrefix.str().c_str());
  }

  if (!DeviceSyncLibraryNames.empty()) {
    if (auto Err =
            loadLibrary(DeviceSyncLibraryNames, "device synchronization",
                        DeviceSyncLibrary, Found)) {
      // The synchronization library is optional; report the failure only as a
      // debug message and continue without device-wide synchronization.
      consumeError(std::move(Err));
    } else {
      DeviceSynchronize = reinterpret_cast<int (*)()>(
          DeviceSyncLibrary.getAddressOfSymbol("hipDeviceSynchronize"));
    }
  }

  Initialized = true;
  return Plugin::success();
}

Error DeviceFFTSupportTy::call(DeviceFFTCallTy CallId, const void *Payload,
                               uint64_t PayloadSize, void *Result,
                               uint64_t ResultSize, void *Stream) {
  if (auto Err = init())
    return Err;

  switch (CallId) {
  case DeviceFFTCallTy::PLAN_MANY: {
    if (!Payload || PayloadSize < sizeof(DeviceFFTPlanManyHeaderTy))
      return Plugin::error(error::ErrorCode::INVALID_ARGUMENT,
                           "invalid FFT PLAN_MANY payload size %" PRIu64,
                           PayloadSize);

    const auto &Header =
        *reinterpret_cast<const DeviceFFTPlanManyHeaderTy *>(Payload);
    const bool HasInEmbed = Header.HasInEmbed != 0;
    const bool HasOutEmbed = Header.HasOutEmbed != 0;

    if (Header.Rank < 1 || Header.Rank > 3)
      return Plugin::error(error::ErrorCode::INVALID_ARGUMENT,
                           "invalid FFT rank %d", Header.Rank);

    if (PayloadSize != deviceFFTPlanManyPayloadSize(Header.Rank, HasInEmbed,
                                                    HasOutEmbed))
      return Plugin::error(error::ErrorCode::INVALID_ARGUMENT,
                           "invalid FFT PLAN_MANY payload size %" PRIu64
                           " for rank %d",
                           PayloadSize, Header.Rank);

    if (!Result || ResultSize != sizeof(uint64_t))
      return Plugin::error(error::ErrorCode::INVALID_ARGUMENT,
                           "invalid FFT PLAN_MANY result buffer");

    int NativeType;
    bool IsDouble;
    switch (Header.Type) {
    case OMPX_DEVICE_FFT_R2C:
      NativeType = NATIVE_FFT_R2C;
      IsDouble = false;
      break;
    case OMPX_DEVICE_FFT_C2R:
      NativeType = NATIVE_FFT_C2R;
      IsDouble = false;
      break;
    case OMPX_DEVICE_FFT_C2C:
      NativeType = NATIVE_FFT_C2C;
      IsDouble = false;
      break;
    case OMPX_DEVICE_FFT_D2Z:
      NativeType = NATIVE_FFT_D2Z;
      IsDouble = true;
      break;
    case OMPX_DEVICE_FFT_Z2D:
      NativeType = NATIVE_FFT_Z2D;
      IsDouble = true;
      break;
    case OMPX_DEVICE_FFT_Z2Z:
      NativeType = NATIVE_FFT_Z2Z;
      IsDouble = true;
      break;
    default:
      return Plugin::error(error::ErrorCode::INVALID_ARGUMENT,
                           "invalid FFT type %d", Header.Type);
    }

    // The trailing arrays follow the fixed header.
    const int32_t *N = reinterpret_cast<const int32_t *>(
        reinterpret_cast<uintptr_t>(Payload) + sizeof(DeviceFFTPlanManyHeaderTy));
    const int32_t *InEmbed = nullptr;
    const int32_t *OutEmbed = nullptr;
    const int32_t *Cursor = N + Header.Rank;
    if (HasInEmbed) {
      InEmbed = Cursor;
      Cursor += Header.Rank;
    }
    if (HasOutEmbed)
      OutEmbed = Cursor;

    NativeFFTHandleTy NativeHandle = 0;
    int Rc = Symbols.PlanMany(&NativeHandle, Header.Rank, N, InEmbed,
                              Header.IStride, Header.IDist, OutEmbed,
                              Header.OStride, Header.ODist, NativeType,
                              Header.Batch);
    if (Rc != 0)
      return Plugin::error(error::ErrorCode::UNKNOWN, "error in %sPlanMany: %d",
                           SymbolPrefix.str().c_str(), Rc);

    const uint64_t Handle = NextHandle.fetch_add(1);
    {
      std::lock_guard<std::mutex> Lock(Mutex);
      Plans[Handle] = {NativeHandle, IsDouble};
    }

    *reinterpret_cast<uint64_t *>(Result) = Handle;
    return Plugin::success();
  }

  case DeviceFFTCallTy::EXEC_C2C: {
    if (!Payload || PayloadSize != sizeof(DeviceFFTExecC2CPayloadTy))
      return Plugin::error(error::ErrorCode::INVALID_ARGUMENT,
                           "invalid FFT EXEC_C2C payload size %" PRIu64,
                           PayloadSize);
    if (ResultSize != 0)
      return Plugin::error(error::ErrorCode::INVALID_ARGUMENT,
                           "invalid FFT EXEC_C2C result buffer");

    const auto &P = *reinterpret_cast<const DeviceFFTExecC2CPayloadTy *>(Payload);
    if (P.Direction != OMPX_DEVICE_FFT_FORWARD &&
        P.Direction != OMPX_DEVICE_FFT_INVERSE)
      return Plugin::error(error::ErrorCode::INVALID_ARGUMENT,
                           "invalid FFT direction %d", P.Direction);

    PlanEntryTy Entry;
    {
      std::lock_guard<std::mutex> Lock(Mutex);
      auto It = Plans.find(P.Plan);
      if (It == Plans.end())
        return Plugin::error(error::ErrorCode::INVALID_ARGUMENT,
                             "invalid FFT plan handle %" PRIu64, P.Plan);
      Entry = It->second;
    }

    // Enqueue the execution on the stream of the device if the vendor library
    // supports streams.
    if (Symbols.SetStream && Stream) {
      if (int Rc = Symbols.SetStream(Entry.NativeHandle, Stream))
        return Plugin::error(error::ErrorCode::UNKNOWN,
                             "error in %sSetStream: %d",
                             SymbolPrefix.str().c_str(), Rc);
    }

    int Rc = Entry.IsDoublePrecision
                 ? Symbols.ExecZ2Z(Entry.NativeHandle, P.In, P.Out, P.Direction)
                 : Symbols.ExecC2C(Entry.NativeHandle, P.In, P.Out,
                                   P.Direction);
    if (Rc != 0)
      return Plugin::error(error::ErrorCode::UNKNOWN,
                           "error in %sExec%s: %d", SymbolPrefix.str().c_str(),
                           Entry.IsDoublePrecision ? "Z2Z" : "C2C", Rc);

    // On runtimes whose streams cannot be shared with the plugin (e.g. HIP
    // on top of an HSA-based plugin), wait for the execution device-wide so
    // that the call keeps its synchronous semantics.
    if (DeviceSynchronize) {
      if (int Rc = DeviceSynchronize())
        return Plugin::error(error::ErrorCode::UNKNOWN,
                             "error waiting for FFT execution: %d", Rc);
    }

    return Plugin::success();
  }

  case DeviceFFTCallTy::DESTROY: {
    if (!Payload || PayloadSize != sizeof(DeviceFFTDestroyPayloadTy))
      return Plugin::error(error::ErrorCode::INVALID_ARGUMENT,
                           "invalid FFT DESTROY payload size %" PRIu64,
                           PayloadSize);
    if (ResultSize != 0)
      return Plugin::error(error::ErrorCode::INVALID_ARGUMENT,
                           "invalid FFT DESTROY result buffer");

    const auto &P = *reinterpret_cast<const DeviceFFTDestroyPayloadTy *>(Payload);

    NativeFFTHandleTy NativeHandle;
    {
      std::lock_guard<std::mutex> Lock(Mutex);
      auto It = Plans.find(P.Plan);
      if (It == Plans.end())
        return Plugin::error(error::ErrorCode::INVALID_ARGUMENT,
                             "invalid FFT plan handle %" PRIu64, P.Plan);
      NativeHandle = It->second.NativeHandle;
      Plans.erase(It);
    }

    int Rc = Symbols.Destroy(NativeHandle);
    if (Rc != 0)
      return Plugin::error(error::ErrorCode::UNKNOWN, "error in %sDestroy: %d",
                           SymbolPrefix.str().c_str(), Rc);
    return Plugin::success();
  }
  }

  return Plugin::error(error::ErrorCode::UNSUPPORTED,
                       "unknown FFT call %u", unsigned(CallId));
}
