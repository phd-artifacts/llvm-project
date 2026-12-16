//===-------- ompx_device_fft.h - Device FFT interface for OpenMP ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Device FFT interface for OpenMP target programs.
//
// These routines allow OpenMP target applications to execute FFT operations
// on a device (as identified by a device number, in the same fashion as the
// omp_target_* routines) without depending directly on a vendor FFT library
// such as cuFFT or hipFFT. The runtime forwards the call to the plugin that
// manages the device:
//
//   - On a local device, the plugin executes the vendor library natively.
//
//   - On a remote device managed by the MPI proxy plugin, the call is
//     serialized and forwarded through the plugin's event system so that the
//     vendor library executes in the remote process that owns the device.
//
// Device buffers must be accessible by the target device, e.g. pointers
// obtained through omp_target_alloc() or through use_device_ptr() in a
// `omp target data` construct.
//
// The plan handles are only valid on the device that created them and must
// not be interpreted by the application.
//
//===----------------------------------------------------------------------===//

#ifndef _OMPX_DEVICE_FFT_H_
#define _OMPX_DEVICE_FFT_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// Opaque handle to a device FFT plan created by ompx_device_fft_plan_many().
/// A valid handle is a non-zero value.
typedef uint64_t ompx_device_fft_handle;

/// Invalid FFT plan handle.
#define OMPX_DEVICE_FFT_INVALID_HANDLE ((ompx_device_fft_handle)0)

/// Transform type of a device FFT plan. The precision is encoded in the type,
/// in the same spirit as the vendor libraries (e.g. cufftType).
typedef enum ompx_device_fft_type {
  OMPX_DEVICE_FFT_R2C = 0, ///< Single precision real-to-complex.
  OMPX_DEVICE_FFT_C2R = 1, ///< Single precision complex-to-real.
  OMPX_DEVICE_FFT_C2C = 2, ///< Single precision complex-to-complex.
  OMPX_DEVICE_FFT_D2Z = 3, ///< Double precision real-to-complex.
  OMPX_DEVICE_FFT_Z2D = 4, ///< Double precision complex-to-real.
  OMPX_DEVICE_FFT_Z2Z = 5, ///< Double precision complex-to-complex.
} ompx_device_fft_type;

/// Direction of a complex-to-complex transform.
#define OMPX_DEVICE_FFT_FORWARD (-1)
#define OMPX_DEVICE_FFT_INVERSE (+1)

/// Create a plan for batched transforms with explicit layout, mirroring the
/// semantics of cufftPlanMany()/hipfftPlanMany():
///
/// \param[out] Plan      Location where the plan handle is stored.
/// \param[in]  Rank      Dimensionality of the transform (1 to 3, may grow).
/// \param[in]  N         Array of \p Rank transform sizes.
/// \param[in]  InEmbed   Storage layout of the input, of \p Rank sizes, or
///                       NULL for the default (packed) layout.
/// \param[in]  IStride  Distance between two consecutive input elements.
/// \param[in]  IDist     Distance between two consecutive input batches.
/// \param[in]  OutEmbed  Storage layout of the output, of \p Rank sizes, or
///                       NULL for the default (packed) layout.
/// \param[in]  OStride   Distance between two consecutive output elements.
/// \param[in]  ODist     Distance between two consecutive output batches.
/// \param[in]  Type      Transform type (ompx_device_fft_type).
/// \param[in]  Batch     Number of transforms in the batch.
/// \param[in]  DeviceNum Device number where the plan is created.
///
/// \returns 0 on success, non-zero otherwise.
int ompx_device_fft_plan_many(ompx_device_fft_handle *Plan, int Rank,
                              const int *N, const int *InEmbed, int IStride,
                              int IDist, const int *OutEmbed, int OStride,
                              int ODist, ompx_device_fft_type Type, int Batch,
                              int DeviceNum);

/// Execute a complex-to-complex transform on the device. \p In and \p Out
/// must be device pointers accessible by \p DeviceNum; they may be equal for
/// in-place transforms. The transform executes synchronously with respect to
/// the caller: when the call returns, the output data is available on the
/// device for subsequent operations on the same device.
///
/// \param[in] Plan      Plan handle created on \p DeviceNum.
/// \param[in] In        Device pointer of the input buffer.
/// \param[in] Out       Device pointer of the output buffer.
/// \param[in] Direction OMPX_DEVICE_FFT_FORWARD or OMPX_DEVICE_FFT_INVERSE.
/// \param[in] DeviceNum Device number where the plan was created.
///
/// \returns 0 on success, non-zero otherwise.
int ompx_device_fft_exec_c2c(ompx_device_fft_handle Plan, void *In, void *Out,
                             int Direction, int DeviceNum);

/// Destroy a plan created on \p DeviceNum. The handle becomes invalid and
/// must not be used afterwards.
///
/// \param[in] Plan      Plan handle created on \p DeviceNum.
/// \param[in] DeviceNum Device number where the plan was created.
///
/// \returns 0 on success, non-zero otherwise.
int ompx_device_fft_destroy(ompx_device_fft_handle Plan, int DeviceNum);

#ifdef __cplusplus
}
#endif

#endif // _OMPX_DEVICE_FFT_H_
