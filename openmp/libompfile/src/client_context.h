#ifndef OMPFILE_CLIENT_CONTEXT_H
#define OMPFILE_CLIENT_CONTEXT_H

#include "abstract_backend.h"
#include "async_write_engine.h"
#include "io_scheduler.h"
#include "ompfile_config.h"
#include "file_interface.h"
#include "ompfile_test_hooks.h"
#include "ompfile_tile_cache.h"
#include "write_behind.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

class OmpFileClientContext {
  // The test placement hook (ompfile_test_hooks.h, test_hooks.cpp) reaches
  // the backend through the context's own queue and token discipline.
  friend int(::ompfile_test_pwrite_on_rank)(int, long, const void *, size_t,
                                           int, const omp_file_io_hint_v1 *);
  friend int(::ompfile_test_open_relative)(const char *, int, int *, int *);

private:
  static OmpFileClientContext *instance;
  // Every knob, read once when the context is created (ompfile_config.h).
  // Declared first: the initializers below read it.
  const ompfile::config::ClientConfig config_;
  std::unique_ptr<IOBackend> io_backend;
  std::unique_ptr<IOScheduler> io_scheduler;
  std::atomic<int> io_resource_token;
  std::atomic<uint64_t> api_call_id{1};
  AsyncWriteEngine async_engine;
  // Handles handed out by a successful open and not yet closed. The scheduler
  // owns handle lifetime, but flush has no scheduler round trip of its own, so
  // the client keeps this set to reject unknown/stale ids instead of reporting
  // "all writes completed" for a file that was never open.
  std::mutex open_handles_mutex;
  std::unordered_set<int> open_handles;

  // The tile cache (LIBOMPFILE_TILE_CACHE_MB, ompfile_tile_cache.h). With it
  // on, opening a file this process holds cached ranges of sends nothing: the
  // caller gets a lazy handle, and the file is opened for real by the first
  // call the cache cannot serve. Every write through this library commits a
  // new version of its file, so every process of the job must run with the
  // knob on; bytes changed by anything else (a POSIX write during the run) are
  // not seen.
  struct LazyHandle {
    std::string Path;
    uint64_t Key = 0;
    int Owner = -1;
    std::mutex Lock;
    int Real = -1; // under Lock
  };
  static constexpr int LazyHandleBase = 1 << 29;
  ompfile::TileCache tile_cache;
  std::atomic<int> next_lazy_handle{LazyHandleBase};
  std::atomic<uint64_t> lazy_opens{0}, lazy_materialized{0},
      version_failures{0};
  std::unordered_map<int, std::shared_ptr<LazyHandle>>
      lazy_handles; // under open_handles_mutex

  std::shared_ptr<LazyHandle> findLazy(int file_handle);
  // The backend's handle behind file_handle, opening a lazy one. -1 with errno
  // when that open fails.
  int backendHandle(int file_handle);
  int openBackendFile(const char *filename, bool drain_async = true);
  int closeBackendFile(int file_handle, int async_rc);
  // in_flight_out: the version's bytes are still on their way to the source.
  bool cacheVersion(uint64_t path_key, uint64_t &version_out,
                    bool &in_flight_out);

  // Write-behind (LIBOMPFILE_WRITE_BEHIND, write_behind.h), proxies only. The
  // protocol is OmpFileFreshnessCommitMode's: a write is announced, cached and
  // queued before the call returns; until it has landed, a process without its
  // copy waits in settleSource before it reads or writes the source itself.
  // A failed write surfaces in every later flush, commit and close of this
  // process, and its version is replaced so that no cached copy outlives it.
  WriteBehindQueue write_behind;
  std::once_flag write_behind_once;
  int write_behind_rank = -1; // this proxy's rank, -1 when off or the origin
  std::unordered_map<int, std::string>
      handle_paths; // real handles, under open_handles_mutex, write-behind only
  std::atomic<uint64_t> settle_waits{0}, settle_wait_us{0}, begin_busy{0};
  int writeBehindRank();
  // False when the write must take the synchronous path instead.
  bool writeBehind(int file_handle, long offset, const void *data, size_t size,
                   const omp_file_io_hint_v1 *hint);
  int landWrite(const WriteBehindQueue::Item &item);
  // Waits until no write of the file is in flight; false on a failed query or
  // a timeout (errno set).
  bool settleSource(uint64_t path_key);
  bool settleHandle(int file_handle);
  // Runs after a write's bytes are on the source, whatever write_rc says (a
  // failed write may have changed some): commits the file's new version and
  // keeps the written range. Returns write_rc, or -1 when the commit failed,
  // because other proxies could then still serve the old bytes.
  int commitCachedWrite(int file_handle, long offset, bool has_offset,
                        const void *data, size_t size, int write_rc);
  int readThroughCache(int file_handle, void *data, size_t size, long offset,
                       const omp_file_io_hint_v1 *hint);

  // The wait a read or synchronous pwrite owes the async queue: the whole
  // queue (LIBOMPFILE_ASYNC_READ_WAIT=range went in Oct 2026; Phase E keys
  // the wait on task-graph edges instead).
  void waitForQueuedWrites();

  // RAII guard for IO resource token
  class IOResourceGuard {
    std::atomic<int> &token;
    std::chrono::milliseconds delay{1};
    static constexpr std::chrono::milliseconds max_delay{100};
  public:
    IOResourceGuard(std::atomic<int> &tok) : token(tok) {
      // Acquire a token with exponential backoff when none available
      while (true) {
        int current = token.load(std::memory_order_relaxed);
        if (current > 0) {
          if (token.compare_exchange_strong(current, current - 1,
                                            std::memory_order_acquire)) {
            break;
          }
        } else {
          std::this_thread::sleep_for(delay);
          // Exponential backoff capped at max_delay
          delay = std::min(delay * 2, max_delay);
        }
      }
    }

    ~IOResourceGuard() {
      token.fetch_add(1, std::memory_order_release);
    }

    // disable copying and moving
    IOResourceGuard(const IOResourceGuard &) = delete;
    IOResourceGuard &operator=(const IOResourceGuard &) = delete;
  };

public:
  OmpFileClientContext();

  ~OmpFileClientContext();

  static OmpFileClientContext &getInstance();

  // Path key and owner rank for a task's I/O footprint (0 / -1 when unknown).
  void taskIoTarget(int file_handle, uint64_t &path_key_out,
                    int &owner_rank_out);

  int openFile(const char *filename);

  int writeFile(int file_handle, const void *data, size_t size);

  int readFile(int file_handle, void *data, size_t size);

  int closeFile(int file_handle);

  int seekFile(int file_handle, long offset);

  bool isOpenHandle(int file_handle);

  // Completion boundary for async writes queued on one handle. This drains the
  // client-side queue only: it does not fsync, and under proxy write-back
  // staging the bytes may still sit in the proxy stage when it returns.
  int flushFile(int file_handle);

  // Same boundary as flushFile, narrowed to the writes tagged with `epoch`.
  // Same contract: client-side queue completion only, no fsync, no stage
  // flush. Writes issued without an epoch hint are not waited on here.
  int flushFileEpoch(int file_handle, uint64_t epoch);

  // Visibility boundary, as opposed to flushFile's queue boundary: when this
  // returns 0, everything written on this handle has reached the source
  // filesystem and another reader can observe it. It is deliberately the
  // expensive one - it drains the handle's queue *and* pushes the proxy stage
  // to the source - so it belongs at a phase boundary, not inside a write wave.
  int commitFile(int file_handle);

  int writeFileAt(int file_handle, const void *data, size_t size, long offset);

  int writeFileAtHint(int file_handle, const void *data, size_t size,
                      long offset, const omp_file_io_hint_v1 *hint);

  // Unified write entry for the C API. When async is requested and the worker
  // path is available, the payload is copied and queued so the caller can
  // pipeline the next issue; otherwise it runs synchronously after draining any
  // in-flight async writes (preserving program order and single-threaded
  // scheduler access). Returns 0/queued-accept or a negative error.
  int submitWrite(int file_handle, long offset, bool has_offset,
                  const void *data, size_t size,
                  const omp_file_io_hint_v1 *hint, bool async);

  // The owned form of submitWrite: no payload copy — the engine writes from
  // the caller's buffer and hands it to `release` once the write has run.
  // Ownership follows the return value and nothing else: zero means the
  // runtime has the buffer (released after the write, whatever its rc, which
  // then surfaces through flush/close like any queued write); non-zero means
  // nothing was queued, `release` was not called and the buffer is still the
  // caller's. Without an async worker the write runs inline under the same
  // rule: released on success, left with the caller on failure.
  int submitWriteOwned(int file_handle, long offset, void *data, size_t size,
                       void (*release)(void *),
                       const omp_file_io_hint_v1 *hint);

  int readFileAt(int file_handle, void *data, size_t size, long offset);

  int readFileAtHint(int file_handle, void *data, size_t size, long offset,
                     const omp_file_io_hint_v1 *hint);

  static void finalize();
};

#endif // OMPFILE_CLIENT_CONTEXT_H
