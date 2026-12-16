//===---- ompx_device_blas.h - Device BLAS/LAPACK interface for OpenMP ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Device BLAS/LAPACK interface for OpenMP target programs.
//
// These routines allow OpenMP target applications to execute BLAS and LAPACK
// operations on a device (as identified by a device number, in the same
// fashion as the omp_target_* routines) without depending directly on a
// vendor math library such as cuBLAS/cuSOLVER or hipBLAS/hipSOLVER. The
// runtime forwards the call to the plugin that manages the device:
//
//   - On a local device, the plugin executes the vendor library natively.
//
//   - On a remote device managed by the MPI proxy plugin, the call is
//     serialized and forwarded through the plugin's event system so that the
//     vendor library executes in the remote process that owns the device.
//
// Matrices follow the cuBLAS convention: column-major storage, single
// precision (S), with an explicit leading dimension. All matrix arguments
// must be device pointers accessible by the device, e.g. pointers obtained
// through omp_target_alloc() or through use_device_ptr() in a
// `omp target data` construct.
//
// The synchronous routines return when the operation has completed on the
// device, so the results are available for subsequent operations on the same
// device. The _async variants follow the convention of
// omp_target_memcpy_async(): they schedule the operation and return
// immediately; the caller establishes dependencies through omp_depend_t
// objects (as in `#pragma omp task depend(...)`) and synchronizes with
// `#pragma omp taskwait`.
//
//===----------------------------------------------------------------------===//

#ifndef _OMPX_DEVICE_BLAS_H_
#define _OMPX_DEVICE_BLAS_H_

/* When compiled as part of libomptarget itself, the runtime-internal copy
 * of the OpenMP types (OpenMP/omp.h) may already be included; pulling the
 * compiler's omp.h on top of it would redefine the OpenMP types. */
#if !defined(OMPTARGET_OPENMP_OMP_H)
#include <omp.h>
#endif
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// Fill mode of a triangular matrix. The values match cublasFillMode_t and
/// hipblasFillMode_t.
#define OMPX_DEVICE_FILL_MODE_LOWER 0
#define OMPX_DEVICE_FILL_MODE_UPPER 1

/// Transposition flag. The values match cublasOperation_t and
/// hipblasOperation_t.
#define OMPX_DEVICE_OP_N 0
#define OMPX_DEVICE_OP_T 1
#define OMPX_DEVICE_OP_C 2

/// Side flag for the triangular routines. The values match cublasSideMode_t
/// and hipblasSideMode_t.
#define OMPX_DEVICE_SIDE_LEFT 0
#define OMPX_DEVICE_SIDE_RIGHT 1

/// Unit-diagonal flag for the triangular routines. The values match
/// cublasDiagType_t and hipblasDiagType_t.
#define OMPX_DEVICE_DIAG_NON_UNIT 0
#define OMPX_DEVICE_DIAG_UNIT 1

/// Cholesky factorization of an N-by-N symmetric positive definite matrix
/// A, mirroring the semantics of cusolverDnSpotrf()/hipsolverSpotrf(). On
/// return, the triangle selected by \p Uplo of A contains the Cholesky
/// factor (L for LOWER, U for UPPER, with A = L*L' or A = U'*U).
///
/// \param[in]     DeviceNum Device number where A is stored.
/// \param[in]     Uplo      OMPX_DEVICE_FILL_MODE_LOWER or _UPPER.
/// \param[in]     N         Order of the matrix.
/// \param[in,out] A         Device pointer of the matrix, overwritten by the
///                          factor.
/// \param[in]     Lda       Leading dimension of A.
/// \param[out]    Info      Optional host location where the LAPACK info
///                          flag is stored (0 on success, i > 0 if the
///                          leading minor of order i is not positive
///                          definite). May be NULL.
///
/// \returns 0 on success (check \p Info for the factorization result),
///          non-zero if the call itself failed.
int ompx_device_blas_spotrf(int DeviceNum, int Uplo, int N, float *A, int Lda,
                            int *Info);

/// Solution of a triangular system with multiple right-hand sides, mirroring
/// the semantics of cublasStrsm()/hipblasStrsm():
/// B := alpha * op(A)^{-1} * B (LEFT) or B := alpha * B * op(A)^{-1} (RIGHT).
///
/// \param[in]     DeviceNum Device number where A and B are stored.
/// \param[in]     Side      OMPX_DEVICE_SIDE_LEFT or OMPX_DEVICE_SIDE_RIGHT.
/// \param[in]     Uplo      OMPX_DEVICE_FILL_MODE_LOWER or _UPPER.
/// \param[in]     Trans     OMPX_DEVICE_OP_N, _T or _C.
/// \param[in]     Diag      OMPX_DEVICE_DIAG_NON_UNIT or _UNIT.
/// \param[in]     M         Number of rows of B.
/// \param[in]     N         Number of columns of B.
/// \param[in]     Alpha     Scalar alpha.
/// \param[in]     A         Device pointer of the triangular matrix.
/// \param[in]     Lda       Leading dimension of A.
/// \param[in,out] B         Device pointer of the right-hand side,
///                          overwritten by the solution.
/// \param[in]     Ldb       Leading dimension of B.
///
/// \returns 0 on success, non-zero otherwise.
int ompx_device_blas_strsm(int DeviceNum, int Side, int Uplo, int Trans,
                           int Diag, int M, int N, float Alpha, const float *A,
                           int Lda, float *B, int Ldb);

/// Symmetric rank-k update, mirroring the semantics of
/// cublasSsyrk()/hipblasSsyrk(): C := alpha*op(A)*op(A)' + beta*C, with C
/// symmetric.
///
/// \param[in]     DeviceNum Device number where A and C are stored.
/// \param[in]     Uplo      OMPX_DEVICE_FILL_MODE_LOWER or _UPPER.
/// \param[in]     Trans     OMPX_DEVICE_OP_N, _T or _C.
/// \param[in]     N         Order of the matrix C.
/// \param[in]     K         Inner dimension.
/// \param[in]     Alpha     Scalar alpha.
/// \param[in]     A         Device pointer of the input matrix.
/// \param[in]     Lda       Leading dimension of A.
/// \param[in]     Beta      Scalar beta.
/// \param[in,out] C         Device pointer of the output matrix.
/// \param[in]     Ldc       Leading dimension of C.
///
/// \returns 0 on success, non-zero otherwise.
int ompx_device_blas_ssyrk(int DeviceNum, int Uplo, int Trans, int N, int K,
                           float Alpha, const float *A, int Lda, float Beta,
                           float *C, int Ldc);

/// General matrix-matrix product, mirroring the semantics of
/// cublasSgemm()/hipblasSgemm(): C := alpha*op(A)*op(B) + beta*C.
///
/// \param[in]     DeviceNum Device number where A, B and C are stored.
/// \param[in]     TransA    OMPX_DEVICE_OP_N, _T or _C.
/// \param[in]     TransB    OMPX_DEVICE_OP_N, _T or _C.
/// \param[in]     M         Number of rows of C.
/// \param[in]     N         Number of columns of C.
/// \param[in]     K         Inner dimension.
/// \param[in]     Alpha     Scalar alpha.
/// \param[in]     A         Device pointer of the first factor.
/// \param[in]     Lda       Leading dimension of A.
/// \param[in]     B         Device pointer of the second factor.
/// \param[in]     Ldb       Leading dimension of B.
/// \param[in]     Beta      Scalar beta.
/// \param[in,out] C         Device pointer of the result matrix.
/// \param[in]     Ldc       Leading dimension of C.
///
/// \returns 0 on success, non-zero otherwise.
int ompx_device_blas_sgemm(int DeviceNum, int TransA, int TransB, int M, int N,
                           int K, float Alpha, const float *A, int Lda,
                           const float *B, int Ldb, float Beta, float *C,
                           int Ldc);

/// Asynchronous variant of ompx_device_blas_spotrf(). The operation is
/// scheduled and the call returns immediately; use \p DepObjList to
/// establish dependencies, as in omp_target_memcpy_async(). \p Info is
/// written when the operation completes.
///
/// \returns 0 if the operation was scheduled, non-zero otherwise.
int ompx_device_blas_spotrf_async(int DeviceNum, int Uplo, int N, float *A,
                                  int Lda, int *Info, int DepObjCount,
                                  omp_depend_t *DepObjList);

/// Asynchronous variant of ompx_device_blas_strsm().
///
/// \returns 0 if the operation was scheduled, non-zero otherwise.
int ompx_device_blas_strsm_async(int DeviceNum, int Side, int Uplo, int Trans,
                                 int Diag, int M, int N, float Alpha,
                                 const float *A, int Lda, float *B, int Ldb,
                                 int DepObjCount, omp_depend_t *DepObjList);

/// Asynchronous variant of ompx_device_blas_ssyrk().
///
/// \returns 0 if the operation was scheduled, non-zero otherwise.
int ompx_device_blas_ssyrk_async(int DeviceNum, int Uplo, int Trans, int N,
                                 int K, float Alpha, const float *A, int Lda,
                                 float Beta, float *C, int Ldc,
                                 int DepObjCount, omp_depend_t *DepObjList);

/// Asynchronous variant of ompx_device_blas_sgemm().
///
/// \returns 0 if the operation was scheduled, non-zero otherwise.
int ompx_device_blas_sgemm_async(int DeviceNum, int TransA, int TransB, int M,
                                 int N, int K, float Alpha, const float *A,
                                 int Lda, const float *B, int Ldb, float Beta,
                                 float *C, int Ldc, int DepObjCount,
                                 omp_depend_t *DepObjList);

#ifdef __cplusplus
}
#endif

#endif // _OMPX_DEVICE_BLAS_H_
