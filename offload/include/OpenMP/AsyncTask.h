//===- OpenMP/AsyncTask.h - Hidden helper task support for libomptarget ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Schedules hidden helper tasks, the mechanism used by the asynchronous
// omp_target_* entry points (e.g. omp_target_memcpy_async) to run a blocking
// operation outside of the calling thread. The caller establishes
// dependencies with omp_depend_t objects (as in `#pragma omp task
// depend(...)`) and synchronizes with `#pragma omp taskwait`.
//
//===----------------------------------------------------------------------===//

#ifndef OMPTARGET_OPENMP_ASYNCTASK_H
#define OMPTARGET_OPENMP_ASYNCTASK_H

#include "OpenMP/InternalTypes.h"
#include "OpenMP/omp.h"

/// Sentinel returned by libompCreateHelperTask when the task could not be
/// allocated; the caller is responsible for releasing \p Args.
#define LIBOMP_HELPER_TASK_ALLOC_FAILED (-1)

/// Schedules \p Fn as a hidden helper task with \p Args as its shared data
/// and \p DepObjCount / \p DepObjList as its dependences. Ownership of
/// \p Args is transferred to the task, which is responsible for deleting
/// it. Returns LIBOMP_HELPER_TASK_ALLOC_FAILED if the task could not be
/// allocated (the caller keeps \p Args). Implemented in API.cpp.
int libompCreateHelperTask(void *Args, int (*Fn)(int32_t, kmp_task_t *),
                           int DepObjCount, omp_depend_t *DepObjList);

/// Type-safe wrapper: on allocation failure, \p Args is deleted with the
/// proper type.
template <class T>
static inline int libomp_helper_task_creation(T *Args,
                                              int (*Fn)(int32_t, kmp_task_t *),
                                              int DepObjCount,
                                              omp_depend_t *DepObjList) {
  int Rc = libompCreateHelperTask(Args, Fn, DepObjCount, DepObjList);
  if (Rc == LIBOMP_HELPER_TASK_ALLOC_FAILED)
    delete Args;
  return Rc;
}

#endif // OMPTARGET_OPENMP_ASYNCTASK_H
