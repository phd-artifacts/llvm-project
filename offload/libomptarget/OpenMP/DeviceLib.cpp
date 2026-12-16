//===--------- DeviceLib.cpp - Device library call API functions ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Implementations of the device library call API functions. These functions
// allow OpenMP target applications to execute vendor device library
// operations (e.g. FFTs) on any device managed by libomptarget, local or
// remote (via a proxy plugin), without depending on the vendor library
// directly.
//
//===----------------------------------------------------------------------===//

#include "PluginManager.h"
#include "device.h"
#include "omptarget.h"

#include "OpenMP/AsyncTask.h"
#include "OpenMP/InternalTypes.h"
#include "OpenMP/Mapping.h"
#include "OpenMP/OMPT/Interface.h"
#include "Shared/Debug.h"
#include "Shared/DeviceLibCalls.h"
#include "Shared/Profile.h"

#include "ompx_device_blas.h"
#include "ompx_device_fft.h"

#include <cinttypes>
#include <cstring>
#include <memory>

#ifdef OMPT_SUPPORT
using namespace llvm::omp::target::ompt;
#endif

namespace {
/// Convert an ompx_device_fft_type into the wire representation.
int32_t fftTypeToInt(ompx_device_fft_type Type) { return static_cast<int32_t>(Type); }
} // anonymous namespace

EXTERN int ompx_device_fft_plan_many(ompx_device_fft_handle *Plan, int Rank,
                                     const int *N, const int *InEmbed,
                                     int IStride, int IDist, const int *OutEmbed,
                                     int OStride, int ODist,
                                     ompx_device_fft_type Type, int Batch,
                                     int DeviceNum) {
  TIMESCOPE();
  OMPT_IF_BUILT(ReturnAddressSetterRAII RA(__builtin_return_address(0)));
  DP("Call to ompx_device_fft_plan_many, device %d, rank %d, type %d, "
     "batch %d\n",
     DeviceNum, Rank, int(Type), Batch);

  if (!Plan || !N || Rank < 1 || Rank > 3 || Batch < 1 ||
      Type < OMPX_DEVICE_FFT_R2C || Type > OMPX_DEVICE_FFT_Z2Z) {
    REPORT("Call to ompx_device_fft_plan_many with invalid arguments\n");
    return OFFLOAD_FAIL;
  }

  auto DeviceOrErr = PM->getDevice(DeviceNum);
  if (!DeviceOrErr)
    FATAL_MESSAGE(DeviceNum, "%s", toString(DeviceOrErr.takeError()).c_str());

  const bool HasInEmbed = InEmbed != nullptr;
  const bool HasOutEmbed = OutEmbed != nullptr;
  const uint64_t PayloadSize =
      deviceFFTPlanManyPayloadSize(Rank, HasInEmbed, HasOutEmbed);

  auto PayloadBuffer = std::make_unique<char[]>(PayloadSize);
  auto &Header =
      *reinterpret_cast<DeviceFFTPlanManyHeaderTy *>(PayloadBuffer.get());

  Header.ResultSize = sizeof(uint64_t);
  Header.Rank = Rank;
  Header.Type = fftTypeToInt(Type);
  Header.Batch = Batch;
  Header.IStride = IStride;
  Header.IDist = IDist;
  Header.OStride = OStride;
  Header.ODist = ODist;
  Header.HasInEmbed = HasInEmbed;
  Header.HasOutEmbed = HasOutEmbed;

  int32_t *Cursor = reinterpret_cast<int32_t *>(PayloadBuffer.get() +
                                                sizeof(DeviceFFTPlanManyHeaderTy));
  std::memcpy(Cursor, N, sizeof(int32_t) * Rank);
  Cursor += Rank;
  if (HasInEmbed) {
    std::memcpy(Cursor, InEmbed, sizeof(int32_t) * Rank);
    Cursor += Rank;
  }
  if (HasOutEmbed)
    std::memcpy(Cursor, OutEmbed, sizeof(int32_t) * Rank);

  uint64_t Handle = OMPX_DEVICE_FFT_INVALID_HANDLE;
  AsyncInfoTy AsyncInfo(*DeviceOrErr);
  int Rc = DeviceOrErr->deviceLibCall(
      DeviceLibIdTy::FFT, uint32_t(DeviceFFTCallTy::PLAN_MANY),
      PayloadBuffer.get(), PayloadSize, &Handle, sizeof(Handle), AsyncInfo);
  if (Rc != OFFLOAD_SUCCESS)
    return Rc;

  *Plan = Handle;
  DP("ompx_device_fft_plan_many returns handle %" PRIu64 "\n", Handle);
  return OFFLOAD_SUCCESS;
}

EXTERN int ompx_device_fft_exec_c2c(ompx_device_fft_handle Plan, void *In,
                                    void *Out, int Direction, int DeviceNum) {
  TIMESCOPE();
  OMPT_IF_BUILT(ReturnAddressSetterRAII RA(__builtin_return_address(0)));
  DP("Call to ompx_device_fft_exec_c2c, device %d, plan %" PRIu64
     ", direction %d\n",
     DeviceNum, Plan, Direction);

  if (Plan == OMPX_DEVICE_FFT_INVALID_HANDLE || !In || !Out ||
      (Direction != OMPX_DEVICE_FFT_FORWARD &&
       Direction != OMPX_DEVICE_FFT_INVERSE)) {
    REPORT("Call to ompx_device_fft_exec_c2c with invalid arguments\n");
    return OFFLOAD_FAIL;
  }

  auto DeviceOrErr = PM->getDevice(DeviceNum);
  if (!DeviceOrErr)
    FATAL_MESSAGE(DeviceNum, "%s", toString(DeviceOrErr.takeError()).c_str());

  DeviceFFTExecC2CPayloadTy Payload;
  Payload.Plan = Plan;
  Payload.In = In;
  Payload.Out = Out;
  Payload.Direction = Direction;
  Payload.Reserved = 0;

  AsyncInfoTy AsyncInfo(*DeviceOrErr);
  int Rc = DeviceOrErr->deviceLibCall(
      DeviceLibIdTy::FFT, uint32_t(DeviceFFTCallTy::EXEC_C2C), &Payload,
      sizeof(Payload), /*Result=*/nullptr, /*ResultSize=*/0, AsyncInfo);

  DP("ompx_device_fft_exec_c2c returns %d\n", Rc);
  return Rc;
}

EXTERN int ompx_device_fft_destroy(ompx_device_fft_handle Plan,
                                   int DeviceNum) {
  TIMESCOPE();
  OMPT_IF_BUILT(ReturnAddressSetterRAII RA(__builtin_return_address(0)));
  DP("Call to ompx_device_fft_destroy, device %d, plan %" PRIu64 "\n",
     DeviceNum, Plan);

  if (Plan == OMPX_DEVICE_FFT_INVALID_HANDLE) {
    REPORT("Call to ompx_device_fft_destroy with invalid arguments\n");
    return OFFLOAD_FAIL;
  }

  auto DeviceOrErr = PM->getDevice(DeviceNum);
  if (!DeviceOrErr)
    FATAL_MESSAGE(DeviceNum, "%s", toString(DeviceOrErr.takeError()).c_str());

  DeviceFFTDestroyPayloadTy Payload;
  Payload.Plan = Plan;

  AsyncInfoTy AsyncInfo(*DeviceOrErr);
  int Rc = DeviceOrErr->deviceLibCall(
      DeviceLibIdTy::FFT, uint32_t(DeviceFFTCallTy::DESTROY), &Payload,
      sizeof(Payload), /*Result=*/nullptr, /*ResultSize=*/0, AsyncInfo);

  DP("ompx_device_fft_destroy returns %d\n", Rc);
  return Rc;
}

//===----------------------------------------------------------------------===//
// BLAS/LAPACK device library calls.
//===----------------------------------------------------------------------===//

namespace {

/// Shared state of an asynchronous BLAS/LAPACK helper task: the wire
/// payload, ready to be handed to the plugin.
struct alignas(8) DeviceBlasTaskArgsTy {
  DeviceBlasCallTy Call;
  uint64_t PayloadSize;
  char Payload[sizeof(DeviceBlasSgemmPayloadTy)];
  int DeviceNum;
  /// Host location of the LAPACK info flag (SPOTRF only), may be null.
  int *Info;
};

/// Execute a BLAS/LAPACK call on \p DeviceNum. Used by the synchronous
/// entry points and by the asynchronous helper tasks.
int deviceBlasCall(int DeviceNum, DeviceBlasCallTy Call, const void *Payload,
                   uint64_t PayloadSize, int *Info) {
  auto DeviceOrErr = PM->getDevice(DeviceNum);
  if (!DeviceOrErr)
    FATAL_MESSAGE(DeviceNum, "%s", toString(DeviceOrErr.takeError()).c_str());

  // SPOTRF reports the LAPACK info flag through the call result.
  int64_t InfoResult = 0;
  bool IsSpotrf = Call == DeviceBlasCallTy::SPOTRF;

  AsyncInfoTy AsyncInfo(*DeviceOrErr);
  int Rc = DeviceOrErr->deviceLibCall(
      DeviceLibIdTy::BLAS, uint32_t(Call),
      const_cast<void *>(Payload), PayloadSize,
      IsSpotrf ? &InfoResult : nullptr, IsSpotrf ? sizeof(InfoResult) : 0,
      AsyncInfo);

  if (Rc == OFFLOAD_SUCCESS && IsSpotrf && Info)
    *Info = static_cast<int>(InfoResult);

  return Rc;
}

/// Hidden helper task executing a scheduled BLAS/LAPACK call.
static int libomp_device_blas_async_task(int32_t Gtid, kmp_task_t *Task) {
  OMPT_IF_BUILT(ReturnAddressSetterRAII RA(__builtin_return_address(0)));
  if (Task == nullptr)
    return OFFLOAD_FAIL;

  DeviceBlasTaskArgsTy *Args =
      reinterpret_cast<DeviceBlasTaskArgsTy *>(Task->shareds);
  if (Args == nullptr)
    return OFFLOAD_FAIL;

  int Rc = deviceBlasCall(Args->DeviceNum, Args->Call, Args->Payload,
                          Args->PayloadSize, Args->Info);
  DP("Asynchronous device BLAS call returns %d\n", Rc);

  delete Args;
  return Rc;
}

/// Schedule a BLAS/LAPACK call as a hidden helper task.
int deviceBlasCallAsync(DeviceBlasCallTy Call, const void *Payload,
                        uint64_t PayloadSize, int DeviceNum, int *Info,
                        int DepObjCount, omp_depend_t *DepObjList) {
  auto *Args = new DeviceBlasTaskArgsTy();
  Args->Call = Call;
  Args->PayloadSize = PayloadSize;
  std::memcpy(Args->Payload, Payload, PayloadSize);
  Args->DeviceNum = DeviceNum;
  Args->Info = Info;

  return libomp_helper_task_creation(Args, &libomp_device_blas_async_task,
                                     DepObjCount, DepObjList);
}

/// Validate the device of a BLAS/LAPACK call. Returns OFFLOAD_FAIL if the
/// device is unknown.
int checkBlasDevice(int DeviceNum) {
  auto DeviceOrErr = PM->getDevice(DeviceNum);
  if (!DeviceOrErr)
    FATAL_MESSAGE(DeviceNum, "%s", toString(DeviceOrErr.takeError()).c_str());
  return OFFLOAD_SUCCESS;
}

} // anonymous namespace

EXTERN int ompx_device_blas_spotrf(int DeviceNum, int Uplo, int N, float *A,
                                   int Lda, int *Info) {
  TIMESCOPE();
  OMPT_IF_BUILT(ReturnAddressSetterRAII RA(__builtin_return_address(0)));
  DP("Call to ompx_device_blas_spotrf, device %d, uplo %d, n %d\n", DeviceNum,
     Uplo, N);

  if (!A || N < 1 || Lda < N) {
    REPORT("Call to ompx_device_blas_spotrf with invalid arguments\n");
    return OFFLOAD_FAIL;
  }
  if (checkBlasDevice(DeviceNum))
    return OFFLOAD_FAIL;

  DeviceBlasSpotrfPayloadTy Payload;
  Payload.A = A;
  Payload.Uplo = Uplo;
  Payload.N = N;
  Payload.Lda = Lda;
  Payload.Reserved = 0;

  int Rc = deviceBlasCall(DeviceNum, DeviceBlasCallTy::SPOTRF, &Payload,
                          sizeof(Payload), Info);

  DP("ompx_device_blas_spotrf returns %d\n", Rc);
  return Rc;
}

EXTERN int ompx_device_blas_strsm(int DeviceNum, int Side, int Uplo,
                                  int Trans, int Diag, int M, int N,
                                  float Alpha, const float *A, int Lda,
                                  float *B, int Ldb) {
  TIMESCOPE();
  OMPT_IF_BUILT(ReturnAddressSetterRAII RA(__builtin_return_address(0)));
  DP("Call to ompx_device_blas_strsm, device %d, m %d, n %d\n", DeviceNum, M,
     N);

  if (!A || !B || M < 1 || N < 1) {
    REPORT("Call to ompx_device_blas_strsm with invalid arguments\n");
    return OFFLOAD_FAIL;
  }
  if (checkBlasDevice(DeviceNum))
    return OFFLOAD_FAIL;

  DeviceBlasStrsmPayloadTy Payload;
  Payload.A = const_cast<float *>(A);
  Payload.B = B;
  Payload.Side = Side;
  Payload.Uplo = Uplo;
  Payload.Trans = Trans;
  Payload.Diag = Diag;
  Payload.M = M;
  Payload.N = N;
  Payload.Lda = Lda;
  Payload.Ldb = Ldb;
  Payload.Alpha = Alpha;
  Payload.Reserved = 0;

  int Rc = deviceBlasCall(DeviceNum, DeviceBlasCallTy::STRSM, &Payload,
                          sizeof(Payload), /*Info=*/nullptr);

  DP("ompx_device_blas_strsm returns %d\n", Rc);
  return Rc;
}

EXTERN int ompx_device_blas_ssyrk(int DeviceNum, int Uplo, int Trans, int N,
                                  int K, float Alpha, const float *A, int Lda,
                                  float Beta, float *C, int Ldc) {
  TIMESCOPE();
  OMPT_IF_BUILT(ReturnAddressSetterRAII RA(__builtin_return_address(0)));
  DP("Call to ompx_device_blas_ssyrk, device %d, n %d, k %d\n", DeviceNum, N,
     K);

  if (!A || !C || N < 1 || K < 1) {
    REPORT("Call to ompx_device_blas_ssyrk with invalid arguments\n");
    return OFFLOAD_FAIL;
  }
  if (checkBlasDevice(DeviceNum))
    return OFFLOAD_FAIL;

  DeviceBlasSsyrkPayloadTy Payload;
  Payload.A = const_cast<float *>(A);
  Payload.C = C;
  Payload.Uplo = Uplo;
  Payload.Trans = Trans;
  Payload.N = N;
  Payload.K = K;
  Payload.Lda = Lda;
  Payload.Ldc = Ldc;
  Payload.Alpha = Alpha;
  Payload.Beta = Beta;

  int Rc = deviceBlasCall(DeviceNum, DeviceBlasCallTy::SSYRK, &Payload,
                          sizeof(Payload), /*Info=*/nullptr);

  DP("ompx_device_blas_ssyrk returns %d\n", Rc);
  return Rc;
}

EXTERN int ompx_device_blas_sgemm(int DeviceNum, int TransA, int TransB, int M,
                                  int N, int K, float Alpha, const float *A,
                                  int Lda, const float *B, int Ldb, float Beta,
                                  float *C, int Ldc) {
  TIMESCOPE();
  OMPT_IF_BUILT(ReturnAddressSetterRAII RA(__builtin_return_address(0)));
  DP("Call to ompx_device_blas_sgemm, device %d, m %d, n %d, k %d\n",
     DeviceNum, M, N, K);

  if (!A || !B || !C || M < 1 || N < 1 || K < 1) {
    REPORT("Call to ompx_device_blas_sgemm with invalid arguments\n");
    return OFFLOAD_FAIL;
  }
  if (checkBlasDevice(DeviceNum))
    return OFFLOAD_FAIL;

  DeviceBlasSgemmPayloadTy Payload;
  Payload.A = const_cast<float *>(A);
  Payload.B = const_cast<float *>(B);
  Payload.C = C;
  Payload.TransA = TransA;
  Payload.TransB = TransB;
  Payload.M = M;
  Payload.N = N;
  Payload.K = K;
  Payload.Lda = Lda;
  Payload.Ldb = Ldb;
  Payload.Ldc = Ldc;
  Payload.Alpha = Alpha;
  Payload.Beta = Beta;

  int Rc = deviceBlasCall(DeviceNum, DeviceBlasCallTy::SGEMM, &Payload,
                          sizeof(Payload), /*Info=*/nullptr);

  DP("ompx_device_blas_sgemm returns %d\n", Rc);
  return Rc;
}

EXTERN int ompx_device_blas_spotrf_async(int DeviceNum, int Uplo, int N,
                                         float *A, int Lda, int *Info,
                                         int DepObjCount,
                                         omp_depend_t *DepObjList) {
  TIMESCOPE();
  OMPT_IF_BUILT(ReturnAddressSetterRAII RA(__builtin_return_address(0)));
  DP("Call to ompx_device_blas_spotrf_async, device %d, uplo %d, n %d\n",
     DeviceNum, Uplo, N);

  if (!A || N < 1 || Lda < N) {
    REPORT("Call to ompx_device_blas_spotrf_async with invalid arguments\n");
    return OFFLOAD_FAIL;
  }
  if (checkBlasDevice(DeviceNum))
    return OFFLOAD_FAIL;

  DeviceBlasSpotrfPayloadTy Payload;
  Payload.A = A;
  Payload.Uplo = Uplo;
  Payload.N = N;
  Payload.Lda = Lda;
  Payload.Reserved = 0;

  return deviceBlasCallAsync(DeviceBlasCallTy::SPOTRF, &Payload,
                             sizeof(Payload), DeviceNum, Info, DepObjCount,
                             DepObjList);
}

EXTERN int ompx_device_blas_strsm_async(int DeviceNum, int Side, int Uplo,
                                        int Trans, int Diag, int M, int N,
                                        float Alpha, const float *A, int Lda,
                                        float *B, int Ldb, int DepObjCount,
                                        omp_depend_t *DepObjList) {
  TIMESCOPE();
  OMPT_IF_BUILT(ReturnAddressSetterRAII RA(__builtin_return_address(0)));
  DP("Call to ompx_device_blas_strsm_async, device %d, m %d, n %d\n",
     DeviceNum, M, N);

  if (!A || !B || M < 1 || N < 1) {
    REPORT("Call to ompx_device_blas_strsm_async with invalid arguments\n");
    return OFFLOAD_FAIL;
  }
  if (checkBlasDevice(DeviceNum))
    return OFFLOAD_FAIL;

  DeviceBlasStrsmPayloadTy Payload;
  Payload.A = const_cast<float *>(A);
  Payload.B = B;
  Payload.Side = Side;
  Payload.Uplo = Uplo;
  Payload.Trans = Trans;
  Payload.Diag = Diag;
  Payload.M = M;
  Payload.N = N;
  Payload.Lda = Lda;
  Payload.Ldb = Ldb;
  Payload.Alpha = Alpha;
  Payload.Reserved = 0;

  return deviceBlasCallAsync(DeviceBlasCallTy::STRSM, &Payload,
                             sizeof(Payload), DeviceNum, /*Info=*/nullptr,
                             DepObjCount, DepObjList);
}

EXTERN int ompx_device_blas_ssyrk_async(int DeviceNum, int Uplo, int Trans,
                                        int N, int K, float Alpha,
                                        const float *A, int Lda, float Beta,
                                        float *C, int Ldc, int DepObjCount,
                                        omp_depend_t *DepObjList) {
  TIMESCOPE();
  OMPT_IF_BUILT(ReturnAddressSetterRAII RA(__builtin_return_address(0)));
  DP("Call to ompx_device_blas_ssyrk_async, device %d, n %d, k %d\n",
     DeviceNum, N, K);

  if (!A || !C || N < 1 || K < 1) {
    REPORT("Call to ompx_device_blas_ssyrk_async with invalid arguments\n");
    return OFFLOAD_FAIL;
  }
  if (checkBlasDevice(DeviceNum))
    return OFFLOAD_FAIL;

  DeviceBlasSsyrkPayloadTy Payload;
  Payload.A = const_cast<float *>(A);
  Payload.C = C;
  Payload.Uplo = Uplo;
  Payload.Trans = Trans;
  Payload.N = N;
  Payload.K = K;
  Payload.Lda = Lda;
  Payload.Ldc = Ldc;
  Payload.Alpha = Alpha;
  Payload.Beta = Beta;

  return deviceBlasCallAsync(DeviceBlasCallTy::SSYRK, &Payload,
                             sizeof(Payload), DeviceNum, /*Info=*/nullptr,
                             DepObjCount, DepObjList);
}

EXTERN int ompx_device_blas_sgemm_async(int DeviceNum, int TransA, int TransB,
                                        int M, int N, int K, float Alpha,
                                        const float *A, int Lda,
                                        const float *B, int Ldb, float Beta,
                                        float *C, int Ldc, int DepObjCount,
                                        omp_depend_t *DepObjList) {
  TIMESCOPE();
  OMPT_IF_BUILT(ReturnAddressSetterRAII RA(__builtin_return_address(0)));
  DP("Call to ompx_device_blas_sgemm_async, device %d, m %d, n %d, k %d\n",
     DeviceNum, M, N, K);

  if (!A || !B || !C || M < 1 || N < 1 || K < 1) {
    REPORT("Call to ompx_device_blas_sgemm_async with invalid arguments\n");
    return OFFLOAD_FAIL;
  }
  if (checkBlasDevice(DeviceNum))
    return OFFLOAD_FAIL;

  DeviceBlasSgemmPayloadTy Payload;
  Payload.A = const_cast<float *>(A);
  Payload.B = const_cast<float *>(B);
  Payload.C = C;
  Payload.TransA = TransA;
  Payload.TransB = TransB;
  Payload.M = M;
  Payload.N = N;
  Payload.K = K;
  Payload.Lda = Lda;
  Payload.Ldb = Ldb;
  Payload.Ldc = Ldc;
  Payload.Alpha = Alpha;
  Payload.Beta = Beta;

  return deviceBlasCallAsync(DeviceBlasCallTy::SGEMM, &Payload,
                             sizeof(Payload), DeviceNum, /*Info=*/nullptr,
                             DepObjCount, DepObjList);
}
