#ifndef OMPFILE_MPP_SHIM_H
#define OMPFILE_MPP_SHIM_H

#include <cstdint>
#include <cstddef>

#include "ompfile_sched.h"

namespace ompfile {
namespace mpp {

bool init();
bool submit(uint64_t token);
bool poll(uint64_t token, bool &done);
void finalize();
bool ping();

bool open(const char *path, int flags, int mode, int &handle);
bool openOnRank(const char *path, int flags, int mode, int rank, int &handle);
bool handleOwnerRank(int handle, int &rank_out);
// Per-task I/O footprint, proxy only (see TaskIoFootprint.h in the MPI plugin).
// taskIoNoteAvailable() is false on the origin, so callers skip the bookkeeping.
enum TaskIoKind : int { TaskIoRead = 0, TaskIoWrite = 1, TaskIoMeta = 2 };
bool taskIoNoteAvailable();
void taskIoNote(uint64_t path_key, int owner_rank, int kind, int64_t offset,
                uint64_t size, double seconds);
// Hands a declared range to libomp; see omp_file_declare_next_task_io. Returns 1
// when libomp kept it, 0 when it did not (or has no such entry point).
int declareNextTaskIo(uint64_t path_key, int64_t offset, uint64_t extent,
                      int is_write);
// Asks `device`'s proxy to run one scheduler I/O task (OMPFILE_IO_TASK_*);
// see io_tasks.cpp. False when the event could not be sent.
bool ioTask(int device, int kind, const char *path, int64_t offset,
            uint64_t extent, int &remote_rc, int &remote_errno);
bool close(int handle);
bool preadEx(int handle, int64_t offset, void *buffer, size_t size,
             size_t &bytes_read);
bool preadNoStageEx(int handle, int64_t offset, void *buffer, size_t size,
                    size_t &bytes_read);
bool dirtyOwnerPreadEx(int handle, int source_rank, uint64_t expected_version,
                       int64_t offset, void *buffer, size_t size,
                       size_t &bytes_read);
struct DirtyOwnerPreadBatchSegment {
  int64_t offset = 0;
  size_t size = 0;
  uint64_t expected_version = 0;
  void *buffer = nullptr;
  size_t bytes_read = 0;
  int status = -1;
  int error = 0;
};
bool dirtyOwnerPreadBatchEx(int handle, int source_rank,
                            DirtyOwnerPreadBatchSegment *segments,
                            size_t segment_count);
bool dirtyOwnerQueryEx(int handle, int source_rank, uint64_t expected_version,
                       int64_t offset, size_t size, int &state_out);
bool pwriteEx(int handle, int64_t offset, const void *buffer, size_t size,
              size_t &bytes_written);
bool freshnessQuery(uint64_t path_key, uint64_t local_version,
                    int requester_rank, uint32_t &decision_out,
                    int &source_rank_out, uint64_t &selected_version_out);
// mode: an ompfile::OmpFileFreshnessCommitMode.
bool freshnessCommit(uint64_t path_key, int writer_rank, uint64_t tile_id,
                     int mode, uint64_t &committed_version_out);
bool freshnessWriteCommit(uint64_t path_key, int writer_rank, uint64_t tile_id,
                          bool write_through_mode,
                          uint64_t &committed_version_out);
bool flushDirtyTile(uint64_t path_key, int &source_rank_out,
                    uint64_t &flushed_version_out);
// Version-free stage flush for omp_file_commit: every proxy pushes its dirty
// stage for this file to the source. Unlike flushDirtyTile this needs no
// freshness version, so it works mid-wave.
bool commitStagePathKey(uint64_t path_key);
bool schedRequest(const ompfile::OmpFileIORequest &request, const char *path,
                  ompfile::OmpFileIOPlan &plan);
bool schedBatchRequest(
    const ompfile::OmpFileIOBatchRequest &request,
    const std::vector<ompfile::OmpFileIOBatchSegment> &segments,
    ompfile::OmpFileIOBatchPlan &plan,
    std::vector<ompfile::OmpFileIOBatchPlanEntry> &entries);

} // namespace mpp
} // namespace ompfile

#endif // OMPFILE_MPP_SHIM_H
