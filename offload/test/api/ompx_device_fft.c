// RUN: %libomptarget-compile-and-run-generic
//
// Exercises the ompx_device_fft_* interface: a batched 2-D C2C transform is
// executed on the default device with a plan created through
// ompx_device_fft_plan_many, once forward and once inverse (in-place), and
// both results are checked against a naive CPU DFT. The same test must pass
// on a local GPU (native plugin) and on a remote GPU (MPI proxy plugin).

// REQUIRES: gpu

#include <complex.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

#include "../../include/ompx_device_fft.h"

#define NX 16
#define NY 8
#define BATCH 2
#define NPER (NX * NY)           // points per transform
#define TOTAL (NPER * BATCH)

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/// Naive 2-D DFT over the layout [batch][y][x] (x fastest), unnormalised.
/// \p Sign is -1 for the forward and +1 for the inverse transform.
static void dft2d(const float _Complex *In, double _Complex *Out, int Sign) {
  for (int Cnt = 0; Cnt < BATCH; ++Cnt)
    for (int Ky = 0; Ky < NY; ++Ky)
      for (int Kx = 0; Kx < NX; ++Kx) {
        double _Complex Acc = 0.0;
        for (int Y = 0; Y < NY; ++Y)
          for (int X = 0; X < NX; ++X) {
            double Ang = Sign * 2.0 * M_PI *
                         (((double)Y * Ky) / NY + ((double)X * Kx) / NX);
            Acc += In[Cnt * NPER + Y * NX + X] * (cos(Ang) + sin(Ang) * I);
          }
        Out[Cnt * NPER + Ky * NX + Kx] = Acc;
      }
}

/// Max |Out - Ref| relative to the largest |Ref| magnitude.
static double rel_error(const float _Complex *Out, const double _Complex *Ref) {
  double MaxMag = 0.0, MaxErr = 0.0;
  for (int K = 0; K < TOTAL; ++K) {
    double Mag = cabs(Ref[K]);
    double Err = cabs((double _Complex)Out[K] - Ref[K]);
    if (Mag > MaxMag)
      MaxMag = Mag;
    if (Err > MaxErr)
      MaxErr = Err;
  }
  return MaxMag > 0.0 ? MaxErr / MaxMag : MaxErr;
}

int main() {
  int Dev = omp_get_default_device();
  int Host = omp_get_initial_device();

  float _Complex *Orig = malloc(TOTAL * sizeof(float _Complex));
  float _Complex *Hst = malloc(TOTAL * sizeof(float _Complex));
  double _Complex *Ref = malloc(TOTAL * sizeof(double _Complex));
  if (!Orig || !Hst || !Ref)
    return 1;

  float _Complex *DevBuf = omp_target_alloc(TOTAL * sizeof(float _Complex), Dev);
  if (!DevBuf) {
    fprintf(stderr, "omp_target_alloc failed\n");
    return 1;
  }

  for (int K = 0; K < TOTAL; ++K)
    Orig[K] = sinf(0.7f * K) + 0.5f * cosf(1.3f * K) * I;

  if (omp_target_memcpy(DevBuf, Orig, TOTAL * sizeof(float _Complex), 0, 0, Dev,
                        Host)) {
    fprintf(stderr, "memcpy in failed\n");
    return 1;
  }

  // Vendor-library layout convention: n[0] is the slowest dimension.
  int N[2] = {NY, NX};
  ompx_device_fft_handle Plan = OMPX_DEVICE_FFT_INVALID_HANDLE;
  if (ompx_device_fft_plan_many(&Plan, 2, N, N, 1, NPER, N, 1, NPER,
                                OMPX_DEVICE_FFT_C2C, BATCH, Dev) ||
      Plan == OMPX_DEVICE_FFT_INVALID_HANDLE) {
    fprintf(stderr, "ompx_device_fft_plan_many failed\n");
    return 1;
  }

  // Forward, in-place, straight on the device pointer.
  if (ompx_device_fft_exec_c2c(Plan, DevBuf, DevBuf, OMPX_DEVICE_FFT_FORWARD,
                               Dev)) {
    fprintf(stderr, "forward exec failed\n");
    return 1;
  }
  if (omp_target_memcpy(Hst, DevBuf, TOTAL * sizeof(float _Complex), 0, 0, Host,
                        Dev)) {
    fprintf(stderr, "memcpy out failed\n");
    return 1;
  }
  dft2d(Orig, Ref, -1);
  double FwdErr = rel_error(Hst, Ref);
  printf("forward relative error: %g\n", FwdErr);
  if (FwdErr > 1e-2) {
    fprintf(stderr, "forward result mismatch (rel err %g)\n", FwdErr);
    return 1;
  }

  // Inverse of the forward spectrum: the vendor libraries do not normalise,
  // so inv(fwd(x)) = NPER * x. The expected result is therefore the original
  // input scaled by NPER, not another DFT of it.
  if (ompx_device_fft_exec_c2c(Plan, DevBuf, DevBuf, OMPX_DEVICE_FFT_INVERSE,
                               Dev)) {
    fprintf(stderr, "inverse exec failed\n");
    return 1;
  }
  if (omp_target_memcpy(Hst, DevBuf, TOTAL * sizeof(float _Complex), 0, 0, Host,
                        Dev)) {
    fprintf(stderr, "memcpy out failed\n");
    return 1;
  }
  for (int K = 0; K < TOTAL; ++K)
    Ref[K] = (double)NPER * Orig[K];
  double InvErr = rel_error(Hst, Ref);
  printf("inverse relative error: %g\n", InvErr);
  if (InvErr > 1e-2) {
    fprintf(stderr, "inverse result mismatch (rel err %g)\n", InvErr);
    return 1;
  }

  if (ompx_device_fft_destroy(Plan, Dev)) {
    fprintf(stderr, "ompx_device_fft_destroy failed\n");
    return 1;
  }
  // Destroying again must fail cleanly (invalid handle), not crash.
  if (ompx_device_fft_destroy(Plan, Dev) == 0) {
    fprintf(stderr, "double destroy unexpectedly succeeded\n");
    return 1;
  }

  omp_target_free(DevBuf, Dev);
  free(Orig);
  free(Hst);
  free(Ref);
  return 0;
}
