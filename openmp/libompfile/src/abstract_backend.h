#ifndef OMPFILE_ABSTRACT_BACKEND_H
#define OMPFILE_ABSTRACT_BACKEND_H

#include "ompfile_sched.h"
#include <cerrno>
#include <stddef.h>

class IOBackend {
public:
  virtual ~IOBackend() {}

  virtual int open(const char *filename) = 0;
  virtual int openWithPlan(const char *filename,
                           const ompfile::OmpFileIOPlan *plan) {
    return open(filename);
  }
  virtual int write(int file_id, const void *data, size_t size) = 0;
  virtual int read(int file_id, void *data, size_t size) = 0;
  virtual int close(int file_id) = 0;
  virtual int seek(int file_id, long offset) = 0;
  virtual int readAt(int file_id, long offset, void *data, size_t size) = 0;
  virtual int readAtWithContext(const ompfile::OmpFileReadRequestContext &ctx,
                                void *data, size_t size) {
    return readAt(ctx.FileHandle, static_cast<long>(ctx.Offset), data, size);
  }
  virtual int writeAtWithContext(const ompfile::OmpFileWriteRequestContext &ctx,
                                 const void *data, size_t size) {
    return writeAt(ctx.FileHandle, static_cast<long>(ctx.Offset), data, size);
  }
  virtual int writeAt(int file_id, long offset, const void *data,
                      size_t size) = 0;

  // Move file_id's remote handle to a handle opened on new_rank and close the
  // old one. Only for a handle that has done no I/O (the writer bind, or the
  // first-read bind when first_read is set).
  virtual int rebindRemoteOwner(int file_id, const char *filename,
                                int new_rank, bool first_read = false) {
    (void)file_id;
    (void)filename;
    (void)new_rank;
    (void)first_read;
    errno = ENOTSUP;
    return -1;
  }

  // Make this handle's already-written bytes visible to another reader and
  // durable on the source filesystem, without closing it. Distinct from the
  // async queue boundary (`omp_file_flush`), which only drains the client-side
  // queue and neither fsyncs nor flushes a proxy stage.
  virtual int commit(int file_id) = 0;
};

#endif // OMPFILE_ABSTRACT_BACKEND_H
