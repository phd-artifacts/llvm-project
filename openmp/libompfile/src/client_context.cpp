#include "client_context.h"
#include "debug_log.h"
#include "mpi.h"
#include "mpp_backend.h"
#include "mpp_shim.h"
#include "ompfile_config.h"
#include "ompfile_keys.h"
#include "ompfile_sched.h"
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

static void applyIoHint(ompfile::OmpFileIOHint &dst,
                        const omp_file_io_hint_v1 *src) {
  dst = {};
  if (!src)
    return;
  if (src->abi_version != OMPFILE_IO_HINT_ABI_VERSION)
    return;
  dst.AbiVersion = src->abi_version;
  dst.HintFlags = src->hint_flags;
  dst.EpochId = src->epoch_id;
  dst.StreamId = src->stream_id;
  dst.TileId = src->tile_id;
  dst.Role = src->role;
}

static int resolveDefaultIOTokens(const ompfile::config::ClientConfig &config) {
  if (config.IoTokensSet) {
    const char *env = config.IoTokensRaw.c_str();
    try {
      const int parsed = std::stoi(env);
      if (parsed > 0)
        return parsed;
    } catch (...) {
    }
    io_log("Invalid LIBOMPFILE_IO_TOKENS='%s'; using runtime default.\n", env);
  }

  int tokens = 4;
  int mpi_initialized = 0;
  MPI_Initialized(&mpi_initialized);
  if (!mpi_initialized)
    return tokens;

  int thread_level = MPI_THREAD_SINGLE;
  MPI_Query_thread(&thread_level);
  if (thread_level < MPI_THREAD_MULTIPLE) {
    tokens = 1;
    io_log("MPI thread level=%d; defaulting LIBOMPFILE_IO_TOKENS to %d for "
           "safe scheduler serialization (override with LIBOMPFILE_IO_TOKENS).\n",
           thread_level, tokens);
  }

  return tokens;
}

static std::mutex &getClientContextInitMutex() {
  static std::mutex init_mutex;
  return init_mutex;
}

OmpFileClientContext *OmpFileClientContext::instance = nullptr;

void OmpFileClientContext::waitForQueuedWrites() {
  if (async_engine.active())
    async_engine.drain();
}

OmpFileClientContext::OmpFileClientContext()
    : config_(ompfile::config::ClientConfig::fromEnvironment()),
      io_resource_token(resolveDefaultIOTokens(config_)),
      tile_cache(config_.tileCacheBytes()) {
  io_log("IO resource slots set to %d\n", io_resource_token.load());
  io_trace("OmpFileClientContext ctor enter this=%p tokens=%d\n",
           static_cast<void *>(this), io_resource_token.load());

  io_log("MPI backend selected\n");
  io_backend = std::make_unique<MppBackend>(config_);

  // HEADNODE is the only scheduler (LIBOMPFILE_SCHEDULER went in Oct 2026).
  io_log("HEADNODE scheduler selected (client mode)\n");
  io_scheduler = createHeadnodeScheduler(*io_backend, config_);

  if (config_.TileCacheMb != 0)
    io_report("tile cache: capacity_mb=%llu enabled=%d\n",
              static_cast<unsigned long long>(config_.TileCacheMb),
              static_cast<int>(tile_cache.enabled()));

  // Wire the async engine to drain queued writes through the same scheduler
  // path (and token semaphore) a synchronous write would take.
  async_engine.configure([this](const AsyncWriteEngine::Task &task) -> int {
    if (!settleHandle(task.handle))
      return -1;
    IOResourceGuard guard(io_resource_token);
    const void *bytes = task.payload();
    const size_t size = task.payloadSize();
    int rc = 0;
    if (!task.has_offset)
      rc = io_scheduler->write(task.handle, bytes, size);
    else if (task.has_hint)
      rc = io_scheduler->writeAtHint(task.handle, task.offset, bytes, size,
                                     &task.hint);
    else
      rc = io_scheduler->writeAt(task.handle, task.offset, bytes, size);
    return commitCachedWrite(task.handle, task.offset, task.has_offset, bytes,
                             size, rc);
  }, config_.AsyncQueueDepth, config_.OptStats.Value);
  write_behind.configure(
      [this](const WriteBehindQueue::Item &item) { return landWrite(item); },
      /*max_depth=*/16);

  io_log("OmpFileClientContext constructor called\n");
  io_trace("OmpFileClientContext ctor done this=%p io_backend=%p "
           "io_scheduler=%p\n",
           static_cast<void *>(this), static_cast<void *>(io_backend.get()),
           static_cast<void *>(io_scheduler.get()));
}

OmpFileClientContext::~OmpFileClientContext() {
  io_trace("OmpFileClientContext dtor this=%p io_backend=%p io_scheduler=%p\n",
           static_cast<void *>(this), static_cast<void *>(io_backend.get()),
           static_cast<void *>(io_scheduler.get()));
  // Queue must already be drained by the last close/read; join the idle
  // worker before tearing down the scheduler it calls into.
  async_engine.shutdown();
  write_behind.shutdown();
  if (write_behind.error() != 0)
    io_report("write-behind: a write failed after its call had returned; the "
              "file on the source is incomplete\n");
  if (tile_cache.enabled() && config_.OptStats.Value) {
    const ompfile::TileCache::Counters C = tile_cache.counters();
    io_report("Tile cache stats: cache_hits=%llu cache_hit_bytes=%llu "
              "cache_misses=%llu cache_stale=%llu cache_inserts=%llu "
              "cache_evictions=%llu cache_bytes=%llu lazy_opens=%llu "
              "lazy_materialized=%llu version_failures=%llu "
              "behind_writes=%llu behind_full_waits=%llu behind_busy=%llu "
              "settle_waits=%llu settle_wait_us=%llu\n",
              static_cast<unsigned long long>(C.Hits),
              static_cast<unsigned long long>(C.HitBytes),
              static_cast<unsigned long long>(C.Misses),
              static_cast<unsigned long long>(C.Stale),
              static_cast<unsigned long long>(C.Inserts),
              static_cast<unsigned long long>(C.Evictions),
              static_cast<unsigned long long>(C.Bytes),
              static_cast<unsigned long long>(lazy_opens.load()),
              static_cast<unsigned long long>(lazy_materialized.load()),
              static_cast<unsigned long long>(version_failures.load()),
              static_cast<unsigned long long>(write_behind.completed()),
              static_cast<unsigned long long>(write_behind.fullWaits()),
              static_cast<unsigned long long>(begin_busy.load()),
              static_cast<unsigned long long>(settle_waits.load()),
              static_cast<unsigned long long>(settle_wait_us.load()));
  }
  io_log("Destroying OmpFileClientContext\n");
}

OmpFileClientContext &OmpFileClientContext::getInstance() {
  io_trace("OmpFileClientContext::getInstance enter instance=%p\n",
           static_cast<void *>(instance));
  const std::lock_guard<std::mutex> lock(getClientContextInitMutex());
  if (instance == nullptr) {
    io_log("Creating new libompfile client instance\n");

    instance = new OmpFileClientContext();
    io_trace_symbol_owner(
        "OmpFileClientContext::getInstance",
        reinterpret_cast<const void *>(&OmpFileClientContext::getInstance));
    io_trace("OmpFileClientContext::getInstance created instance=%p\n",
             static_cast<void *>(instance));
    std::atexit(&OmpFileClientContext::finalize);
  } else {
    io_trace("OmpFileClientContext::getInstance reuse instance=%p\n",
             static_cast<void *>(instance));
  }

  return *instance;
}

std::shared_ptr<OmpFileClientContext::LazyHandle>
OmpFileClientContext::findLazy(int file_handle) {
  if (file_handle < LazyHandleBase)
    return nullptr;
  std::lock_guard<std::mutex> lock(open_handles_mutex);
  auto it = lazy_handles.find(file_handle);
  return it != lazy_handles.end() ? it->second : nullptr;
}

int OmpFileClientContext::backendHandle(int file_handle) {
  const std::shared_ptr<LazyHandle> lazy = findLazy(file_handle);
  if (!lazy)
    return file_handle;
  std::lock_guard<std::mutex> lock(lazy->Lock);
  if (lazy->Real < 0) {
    lazy->Real = openBackendFile(lazy->Path.c_str());
    if (lazy->Real >= 0)
      lazy_materialized.fetch_add(1, std::memory_order_relaxed);
  }
  return lazy->Real;
}

int OmpFileClientContext::openFile(const char *filename) {
  int owner = -1;
  if (tile_cache.enabled() && filename && filename[0] != '\0' &&
      tile_cache.holds(ompfile::keys::pathKey(filename), owner)) {
    auto lazy = std::make_shared<LazyHandle>();
    lazy->Path = filename;
    lazy->Key = ompfile::keys::pathKey(filename);
    lazy->Owner = owner;
    std::lock_guard<std::mutex> lock(open_handles_mutex);
    int id = next_lazy_handle.fetch_add(1, std::memory_order_relaxed);
    if (id >= LazyHandleBase) {
      lazy_handles.emplace(id, std::move(lazy));
      open_handles.insert(id);
      lazy_opens.fetch_add(1, std::memory_order_relaxed);
      return id;
    }
    // Ids ran out (the counter wrapped): open for real from here on.
    next_lazy_handle.store(-1, std::memory_order_relaxed);
  }
  return openBackendFile(filename);
}

// Versions are kept apart from the tile-hint freshness entries of the same
// path.
static uint64_t cacheVersionKey(uint64_t path_key) {
  return ompfile::keys::tileKey(path_key, 0x74696c6563616368ULL);
}

bool OmpFileClientContext::cacheVersion(uint64_t path_key,
                                        uint64_t &version_out,
                                        bool &in_flight_out) {
  in_flight_out = false;
  uint32_t decision = 0;
  int source_rank = -1;
  // Only the version is used; rank 0 stands in as requester because the
  // origin is no proxy.
  if (path_key != 0 &&
      ompfile::mpp::freshnessQuery(cacheVersionKey(path_key),
                                   /*local_version=*/0, /*requester_rank=*/0,
                                   decision, source_rank, version_out)) {
    in_flight_out = decision != static_cast<uint32_t>(
                                    ompfile::OmpFileFreshnessDecision::READ_PFS);
    return true;
  }
  version_failures.fetch_add(1, std::memory_order_relaxed);
  return false;
}

// A landing write takes milliseconds; this only ends a wait on a process that
// will never finish one.
static constexpr std::chrono::seconds kSettleTimeout{120};
static constexpr std::chrono::microseconds kSettlePoll{100};

bool OmpFileClientContext::settleSource(uint64_t path_key) {
  if (!config_.WriteBehind || !tile_cache.enabled() || path_key == 0)
    return true;
  const auto start = std::chrono::steady_clock::now();
  for (bool waited = false;; waited = true) {
    uint64_t version = 0;
    bool in_flight = false;
    if (!cacheVersion(path_key, version, in_flight)) {
      errno = EIO;
      return false;
    }
    const auto elapsed = std::chrono::steady_clock::now() - start;
    if (!in_flight) {
      if (waited) {
        settle_waits.fetch_add(1, std::memory_order_relaxed);
        settle_wait_us.fetch_add(
            static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(elapsed)
                    .count()),
            std::memory_order_relaxed);
      }
      return true;
    }
    if (elapsed > kSettleTimeout) {
      io_report("write-behind: gave up waiting for a write in flight\n");
      errno = ETIMEDOUT;
      return false;
    }
    std::this_thread::sleep_for(kSettlePoll);
  }
}

bool OmpFileClientContext::settleHandle(int file_handle) {
  if (!config_.WriteBehind || !tile_cache.enabled())
    return true;
  uint64_t path_key = 0;
  int owner = -1;
  taskIoTarget(file_handle, path_key, owner);
  return settleSource(path_key);
}

int OmpFileClientContext::writeBehindRank() {
  std::call_once(write_behind_once, [this] {
    int initialized = 0, level = MPI_THREAD_SINGLE, rank = -1, size = 0;
    if (!config_.WriteBehind || !tile_cache.enabled())
      return;
    MPI_Initialized(&initialized);
    if (!initialized)
      return;
    MPI_Query_thread(&level);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    // The top rank is the origin, which the version table does not accept as
    // a holder; its writes stay synchronous.
    if (level == MPI_THREAD_MULTIPLE && rank + 1 < size)
      write_behind_rank = rank;
  });
  return write_behind_rank;
}

bool OmpFileClientContext::writeBehind(int file_handle, long offset,
                                       const void *data, size_t size,
                                       const omp_file_io_hint_v1 *hint) {
  const int rank = writeBehindRank();
  if (rank < 0 || !data || !tile_cache.fits(offset, size))
    return false;
  WriteBehindQueue::Item item;
  if (const std::shared_ptr<LazyHandle> lazy = findLazy(file_handle)) {
    item.path = lazy->Path;
  } else {
    std::lock_guard<std::mutex> lock(open_handles_mutex);
    auto it = handle_paths.find(file_handle);
    if (it == handle_paths.end())
      return false;
    item.path = it->second;
  }
  int owner = -1;
  taskIoTarget(file_handle, item.path_key, owner);
  if (item.path_key == 0 || write_behind.error() != 0)
    return false;

  uint64_t version = 0;
  while (!ompfile::mpp::freshnessCommit(
      cacheVersionKey(item.path_key), rank, /*tile_id=*/0,
      ompfile::OMPFILE_COMMIT_IN_FLIGHT_BEGIN, version)) {
    // Another proxy's write of this file is landing: ours goes after it.
    if (errno != EBUSY || !settleSource(item.path_key))
      return false;
    begin_busy.fetch_add(1, std::memory_order_relaxed);
  }
  item.offset = offset;
  item.size = size;
  item.data =
      tile_cache.insert(item.path_key, version, offset, data, size, owner);
  if (hint) {
    item.has_hint = true;
    applyIoHint(item.hint, hint);
  }
  const uint64_t path_key = item.path_key;
  if (write_behind.enqueue(std::move(item)))
    return true;
  // Shutting down: withdraw the announcement and write synchronously.
  tile_cache.drop(path_key);
  (void)ompfile::mpp::freshnessCommit(cacheVersionKey(path_key), rank,
                                      /*tile_id=*/0,
                                      ompfile::OMPFILE_COMMIT_IN_FLIGHT_END,
                                      version);
  return false;
}

int OmpFileClientContext::landWrite(const WriteBehindQueue::Item &item) {
  const uint64_t key = cacheVersionKey(item.path_key);
  int rc = -1;
  // Its own open, so the issuing task's close need not wait. Not draining the
  // async engine: its worker may be waiting for this very write.
  const int handle = openBackendFile(item.path.c_str(), /*drain_async=*/false);
  if (handle >= 0) {
    {
      IOResourceGuard guard(io_resource_token);
      rc = item.has_hint
               ? io_scheduler->writeAtHint(handle, item.offset, item.data.get(),
                                           item.size, &item.hint)
               : io_scheduler->writeAt(handle, item.offset, item.data.get(),
                                       item.size);
    }
    if (closeBackendFile(handle, /*async_rc=*/0) != 0)
      rc = -1;
  }
  uint64_t version = 0;
  if (rc != 0) {
    io_report("write-behind: write of %zu bytes at %ld to %s failed "
              "(errno=%d)\n",
              item.size, item.offset, item.path.c_str(), errno);
    tile_cache.drop(item.path_key);
    (void)ompfile::mpp::freshnessCommit(key, write_behind_rank, /*tile_id=*/0,
                                        ompfile::OMPFILE_COMMIT_WRITE_THROUGH,
                                        version);
  }
  if (!ompfile::mpp::freshnessCommit(key, write_behind_rank, /*tile_id=*/0,
                                     ompfile::OMPFILE_COMMIT_IN_FLIGHT_END,
                                     version)) {
    version_failures.fetch_add(1, std::memory_order_relaxed);
    rc = -1;
  }
  return rc;
}

int OmpFileClientContext::commitCachedWrite(int file_handle, long offset,
                                            bool has_offset, const void *data,
                                            size_t size, int write_rc) {
  if (!tile_cache.enabled())
    return write_rc;
  const int write_errno = errno;
  uint64_t path_key = 0;
  int owner = -1;
  taskIoTarget(file_handle, path_key, owner);
  if (path_key == 0) // not an open file: nothing was written
    return write_rc;
  uint64_t version = 0;
  if (!ompfile::mpp::freshnessWriteCommit(
          cacheVersionKey(path_key), /*writer_rank=*/owner >= 0 ? owner : 0,
          /*tile_id=*/0, /*write_through_mode=*/true, version)) {
    version_failures.fetch_add(1, std::memory_order_relaxed);
    tile_cache.drop(path_key);
    if (write_rc != 0)
      errno = write_errno;
    else if (errno == 0)
      errno = EIO;
    return write_rc != 0 ? write_rc : -1;
  }
  if (write_rc == 0 && has_offset)
    tile_cache.insert(path_key, version, offset, data, size, owner);
  errno = write_errno;
  return write_rc;
}

int OmpFileClientContext::readThroughCache(int file_handle, void *data,
                                           size_t size, long offset,
                                           const omp_file_io_hint_v1 *hint) {
  uint64_t path_key = 0;
  int owner = -1;
  taskIoTarget(file_handle, path_key, owner);
  uint64_t version = 0;
  bool in_flight = false;
  // Asked before the source is read: a write that lands meanwhile commits a
  // later version, which outdates what is stored below.
  bool versioned = size > 0 && offset >= 0 && data != nullptr &&
                   cacheVersion(path_key, version, in_flight);
  if (versioned && tile_cache.lookup(path_key, version, offset, data, size))
    return 0;
  if (versioned && in_flight) {
    // The source does not have this version yet.
    if (!settleSource(path_key))
      return -1;
    versioned = cacheVersion(path_key, version, in_flight) && !in_flight;
  } else if (!versioned && config_.WriteBehind && path_key != 0 && size > 0 &&
             offset >= 0 && data != nullptr) {
    // Without an answer the source may be missing a write in flight.
    errno = EIO;
    return -1;
  }
  const int handle = backendHandle(file_handle);
  if (handle < 0)
    return -1;
  ompfile::OmpFileIOHint internal_hint{};
  applyIoHint(internal_hint, hint);
  int rc = 0;
  {
    IOResourceGuard guard(io_resource_token);
    rc = hint ? io_scheduler->readAtHint(handle, offset, data, size,
                                         &internal_hint)
              : io_scheduler->readAt(handle, offset, data, size);
  }
  if (rc == 0 && versioned) {
    // Again: the first read of a file can move its owner here.
    taskIoTarget(handle, path_key, owner);
    tile_cache.insert(path_key, version, offset, data, size, owner);
  }
  return rc;
}

int OmpFileClientContext::openBackendFile(const char *filename,
                                          bool drain_async) {
  const uint64_t call_id =
      api_call_id.fetch_add(1, std::memory_order_relaxed);
  io_trace("ctx=%p call=%llu openFile enter filename=%s tokens=%d\n",
           static_cast<void *>(this),
           static_cast<unsigned long long>(call_id),
           filename ? filename : "(null)", io_resource_token.load());
  if (drain_async && async_engine.active())
    async_engine.drain();
  IOResourceGuard guard(io_resource_token);
  const int rc = io_scheduler->open(filename);
  if (rc >= 0) {
    {
      std::lock_guard<std::mutex> lock(open_handles_mutex);
      open_handles.insert(rc);
      if (config_.WriteBehind)
        handle_paths[rc] = filename;
    }
    // A recycled file id must not inherit the previous owner's async rc.
    async_engine.forgetHandle(rc);
  }
  io_trace("ctx=%p call=%llu openFile exit rc=%d tokens=%d\n",
           static_cast<void *>(this),
           static_cast<unsigned long long>(call_id), rc,
           io_resource_token.load());
  return rc;
}

int OmpFileClientContext::writeFile(int file_handle, const void *data,
                                    size_t size) {
  file_handle = backendHandle(file_handle);
  if (!settleHandle(file_handle))
    return -1;
  IOResourceGuard guard(io_resource_token);
  return commitCachedWrite(file_handle, 0, /*has_offset=*/false, data, size,
                           io_scheduler->write(file_handle, data, size));
}

int OmpFileClientContext::readFile(int file_handle, void *data, size_t size) {
  if (async_engine.active())
    async_engine.drain();
  file_handle = backendHandle(file_handle);
  if (!settleHandle(file_handle))
    return -1;
  IOResourceGuard guard(io_resource_token);
  return io_scheduler->read(file_handle, data, size);
}

int OmpFileClientContext::closeFile(int file_handle) {
  const uint64_t call_id =
      api_call_id.fetch_add(1, std::memory_order_relaxed);
  io_trace("ctx=%p call=%llu closeFile enter file_handle=%d tokens=%d\n",
           static_cast<void *>(this),
           static_cast<unsigned long long>(call_id), file_handle,
           io_resource_token.load());
  // Every queued async write must physically complete before the file is
  // closed; this is the pipeline's join point. Draining all (not just this
  // handle) also keeps scheduler/headnode state single-threaded. Always drain
  // (even if the queue already emptied) so a sticky async-write failure is
  // surfaced here rather than silently swallowed.
  int async_rc = async_engine.drain();
  if (async_rc == 0)
    async_rc = write_behind.error(); // not a wait: see writeBehind
  if (async_rc != 0)
    io_log("closeFile: a queued async write failed (rc=%d) before close of "
           "handle %d\n",
           async_rc, file_handle);
  if (const std::shared_ptr<LazyHandle> lazy = findLazy(file_handle)) {
    {
      std::lock_guard<std::mutex> lock(open_handles_mutex);
      lazy_handles.erase(file_handle);
      open_handles.erase(file_handle);
    }
    std::lock_guard<std::mutex> lock(lazy->Lock);
    if (lazy->Real < 0)
      return async_rc != 0 ? -1 : 0;
    return closeBackendFile(lazy->Real, async_rc);
  }
  const int rc = closeBackendFile(file_handle, async_rc);
  io_trace("ctx=%p call=%llu closeFile exit rc=%d tokens=%d\n",
           static_cast<void *>(this),
           static_cast<unsigned long long>(call_id), rc,
           io_resource_token.load());
  return rc;
}

int OmpFileClientContext::closeBackendFile(int file_handle, int async_rc) {
  IOResourceGuard guard(io_resource_token);
  const int rc = io_scheduler->close(file_handle);
  if (rc == 0) {
    {
      std::lock_guard<std::mutex> lock(open_handles_mutex);
      open_handles.erase(file_handle);
      handle_paths.erase(file_handle);
    }
    async_engine.forgetHandle(file_handle);
  }
  if (rc == 0 && async_rc != 0)
    return -1; // surface the async write failure the close would otherwise hide
  return rc;
}

int OmpFileClientContext::seekFile(int file_handle, long offset) {
  if (async_engine.active())
    async_engine.drain();
  file_handle = backendHandle(file_handle);
  IOResourceGuard guard(io_resource_token);
  return io_scheduler->seek(file_handle, offset);
}

bool OmpFileClientContext::isOpenHandle(int file_handle) {
  if (file_handle < 0)
    return false;
  std::lock_guard<std::mutex> lock(open_handles_mutex);
  return open_handles.count(file_handle) != 0;
}

int OmpFileClientContext::flushFile(int file_handle) {
  const uint64_t call_id =
      api_call_id.fetch_add(1, std::memory_order_relaxed);
  io_trace("ctx=%p call=%llu flushFile enter file_handle=%d tokens=%d\n",
           static_cast<void *>(this),
           static_cast<unsigned long long>(call_id), file_handle,
           io_resource_token.load());
  if (!isOpenHandle(file_handle)) {
    io_log("flushFile: invalid file handle %d\n", file_handle);
    io_trace("ctx=%p call=%llu flushFile exit rc=-1 reason=bad-handle\n",
             static_cast<void *>(this),
             static_cast<unsigned long long>(call_id));
    errno = EBADF;
    return -1;
  }
  // Every write this process has in flight, not only this file's.
  if (const int behind_rc = write_behind.drain(); behind_rc != 0)
    return behind_rc;
  file_handle = backendHandle(file_handle);
  if (file_handle < 0)
    return -1;
  const int rc = async_engine.flushHandle(file_handle);
  if (rc != 0)
    io_log("flushFile: a queued async write failed (rc=%d) for handle %d\n",
           rc, file_handle);
  io_trace("ctx=%p call=%llu flushFile exit rc=%d tokens=%d\n",
           static_cast<void *>(this),
           static_cast<unsigned long long>(call_id), rc,
           io_resource_token.load());
  return rc;
}

int OmpFileClientContext::flushFileEpoch(int file_handle, uint64_t epoch) {
  const uint64_t call_id =
      api_call_id.fetch_add(1, std::memory_order_relaxed);
  io_trace("ctx=%p call=%llu flushFileEpoch enter file_handle=%d epoch=%llu "
           "tokens=%d\n",
           static_cast<void *>(this),
           static_cast<unsigned long long>(call_id), file_handle,
           static_cast<unsigned long long>(epoch),
           io_resource_token.load());
  if (!isOpenHandle(file_handle)) {
    io_log("flushFileEpoch: invalid file handle %d\n", file_handle);
    io_trace("ctx=%p call=%llu flushFileEpoch exit rc=-1 reason=bad-handle\n",
             static_cast<void *>(this),
             static_cast<unsigned long long>(call_id));
    errno = EBADF;
    return -1;
  }
  // Every write this process has in flight, not only this file's.
  if (const int behind_rc = write_behind.drain(); behind_rc != 0)
    return behind_rc;
  file_handle = backendHandle(file_handle);
  if (file_handle < 0)
    return -1;
  const int rc = async_engine.flushEpoch(file_handle, epoch);
  if (rc != 0)
    io_log("flushFileEpoch: a queued async write failed (rc=%d) for handle "
           "%d epoch %llu\n",
           rc, file_handle, static_cast<unsigned long long>(epoch));
  io_trace("ctx=%p call=%llu flushFileEpoch exit rc=%d tokens=%d\n",
           static_cast<void *>(this),
           static_cast<unsigned long long>(call_id), rc,
           io_resource_token.load());
  return rc;
}

int OmpFileClientContext::commitFile(int file_handle) {
  const uint64_t call_id =
      api_call_id.fetch_add(1, std::memory_order_relaxed);
  io_trace("ctx=%p call=%llu commitFile enter file_handle=%d tokens=%d\n",
           static_cast<void *>(this),
           static_cast<unsigned long long>(call_id), file_handle,
           io_resource_token.load());
  if (!isOpenHandle(file_handle)) {
    io_log("commitFile: invalid file handle %d\n", file_handle);
    io_trace("ctx=%p call=%llu commitFile exit rc=-1 reason=bad-handle\n",
             static_cast<void *>(this),
             static_cast<unsigned long long>(call_id));
    errno = EBADF;
    return -1;
  }
  // Queued async writes are part of what the caller means by "what I wrote",
  // so they have to land before the stage is pushed to the source. A failure
  // here means the data is incomplete, and committing it would be a lie.
  if (const int behind_rc = write_behind.drain(); behind_rc != 0)
    return behind_rc;
  file_handle = backendHandle(file_handle);
  if (file_handle < 0)
    return -1;
  const int flush_rc = async_engine.flushHandle(file_handle);
  if (flush_rc != 0) {
    io_log("commitFile: a queued async write failed (rc=%d) for handle %d\n",
           flush_rc, file_handle);
    io_trace("ctx=%p call=%llu commitFile exit rc=%d reason=queued-write\n",
             static_cast<void *>(this),
             static_cast<unsigned long long>(call_id), flush_rc);
    return flush_rc;
  }
  IOResourceGuard guard(io_resource_token);
  const int rc = io_scheduler->commit(file_handle);
  io_trace("ctx=%p call=%llu commitFile exit rc=%d tokens=%d\n",
           static_cast<void *>(this),
           static_cast<unsigned long long>(call_id), rc,
           io_resource_token.load());
  return rc;
}

int OmpFileClientContext::writeFileAt(int file_handle, const void *data,
                                      size_t size, long offset) {
  if (!settleHandle(file_handle))
    return -1;
  IOResourceGuard guard(io_resource_token);
  return commitCachedWrite(
      file_handle, offset, /*has_offset=*/true, data, size,
      io_scheduler->writeAt(file_handle, offset, data, size));
}

int OmpFileClientContext::writeFileAtHint(int file_handle, const void *data,
                                          size_t size, long offset,
                                          const omp_file_io_hint_v1 *hint) {
  ompfile::OmpFileIOHint internal_hint{};
  applyIoHint(internal_hint, hint);
  if (!settleHandle(file_handle))
    return -1;
  IOResourceGuard guard(io_resource_token);
  return commitCachedWrite(
      file_handle, offset, /*has_offset=*/true, data, size,
      io_scheduler->writeAtHint(file_handle, offset, data, size,
                                hint ? &internal_hint : nullptr));
}

void OmpFileClientContext::taskIoTarget(int file_handle, uint64_t &path_key_out,
                                        int &owner_rank_out) {
  if (const std::shared_ptr<LazyHandle> lazy = findLazy(file_handle)) {
    std::lock_guard<std::mutex> lock(lazy->Lock);
    if (lazy->Real < 0) {
      path_key_out = lazy->Key;
      owner_rank_out = lazy->Owner;
      return;
    }
    file_handle = lazy->Real;
  }
  // MppBackend is the only backend (see the constructor).
  static_cast<MppBackend &>(*io_backend)
      .taskIoTarget(file_handle, path_key_out, owner_rank_out);
}

int OmpFileClientContext::submitWrite(int file_handle, long offset,
                                      bool has_offset, const void *data,
                                      size_t size,
                                      const omp_file_io_hint_v1 *hint,
                                      bool async) {
  if (has_offset && writeBehindRank() >= 0 && isOpenHandle(file_handle)) {
    waitForQueuedWrites(); // owned writes queued before this one
    if (writeBehind(file_handle, offset, data, size, hint))
      return 0;
  }
  file_handle = backendHandle(file_handle);
  if (async && async_engine.available()) {
    AsyncWriteEngine::Task task;
    task.handle = file_handle;
    task.offset = offset;
    task.has_offset = has_offset;
    if (hint) {
      task.has_hint = true;
      applyIoHint(task.hint, hint);
    }
    const char *bytes = static_cast<const char *>(data);
    task.data.assign(bytes, bytes + size);
    return async_engine.enqueue(std::move(task));
  }
  if (has_offset) {
    // A synchronous pwrite behind queued async ones must land after them.
    waitForQueuedWrites();
    if (hint)
      return writeFileAtHint(file_handle, data, size, offset, hint);
    return writeFileAt(file_handle, data, size, offset);
  }
  if (async_engine.active())
    async_engine.drain();
  return writeFile(file_handle, data, size);
}

int OmpFileClientContext::submitWriteOwned(int file_handle, long offset,
                                           void *data, size_t size,
                                           void (*release)(void *),
                                           const omp_file_io_hint_v1 *hint) {
  assert(release && "submitWriteOwned expects a resolved release callback");
  if (!isOpenHandle(file_handle)) {
    io_log("submitWriteOwned: invalid file handle %d\n", file_handle);
    errno = EBADF;
    return -1;
  }
  file_handle = backendHandle(file_handle);
  if (file_handle < 0)
    return -1;
  if (async_engine.available()) {
    AsyncWriteEngine::Task task;
    task.handle = file_handle;
    task.offset = offset;
    task.has_offset = true;
    if (hint) {
      task.has_hint = true;
      applyIoHint(task.hint, hint);
    }
    task.owned = data;
    task.owned_size = size;
    task.release = release;
    // A refused task is never moved into the queue, so `data` is untouched
    // and stays the caller's, as the contract above promises.
    return async_engine.enqueue(std::move(task));
  }
  if (async_engine.active())
    async_engine.drain();
  const int rc = hint ? writeFileAtHint(file_handle, data, size, offset, hint)
                      : writeFileAt(file_handle, data, size, offset);
  if (rc == 0)
    release(data);
  return rc;
}

int OmpFileClientContext::readFileAt(int file_handle, void *data, size_t size,
                                     long offset) {
  const uint64_t call_id =
      api_call_id.fetch_add(1, std::memory_order_relaxed);
  io_trace("ctx=%p call=%llu readFileAt enter file_handle=%d offset=%ld "
           "size=%zu tokens=%d\n",
           static_cast<void *>(this),
           static_cast<unsigned long long>(call_id), file_handle, offset,
           size, io_resource_token.load());
  waitForQueuedWrites();
  if (tile_cache.enabled())
    return readThroughCache(file_handle, data, size, offset, nullptr);
  IOResourceGuard guard(io_resource_token);
  const int rc = io_scheduler->readAt(file_handle, offset, data, size);
  io_trace("ctx=%p call=%llu readFileAt exit rc=%d tokens=%d\n",
           static_cast<void *>(this),
           static_cast<unsigned long long>(call_id), rc,
           io_resource_token.load());
  return rc;
}

int OmpFileClientContext::readFileAtHint(int file_handle, void *data,
                                         size_t size, long offset,
                                         const omp_file_io_hint_v1 *hint) {
  const uint64_t call_id =
      api_call_id.fetch_add(1, std::memory_order_relaxed);
  io_trace("ctx=%p call=%llu readFileAtHint enter file_handle=%d offset=%ld "
           "size=%zu tokens=%d\n",
           static_cast<void *>(this),
           static_cast<unsigned long long>(call_id), file_handle, offset,
           size, io_resource_token.load());
  ompfile::OmpFileIOHint internal_hint{};
  applyIoHint(internal_hint, hint);
  waitForQueuedWrites();
  if (tile_cache.enabled())
    return readThroughCache(file_handle, data, size, offset, hint);
  IOResourceGuard guard(io_resource_token);
  const int rc = io_scheduler->readAtHint(file_handle, offset, data, size,
                                          hint ? &internal_hint : nullptr);
  io_trace("ctx=%p call=%llu readFileAtHint exit rc=%d tokens=%d\n",
           static_cast<void *>(this),
           static_cast<unsigned long long>(call_id), rc,
           io_resource_token.load());
  return rc;
}

void OmpFileClientContext::finalize() {
  io_trace("OmpFileClientContext::finalize enter instance=%p\n",
           static_cast<void *>(instance));
  if (instance != nullptr) {
    io_log("Finalizing OmpFileClientContext\n");
    delete instance;
    instance = nullptr;
  }
  io_trace("OmpFileClientContext::finalize exit instance=%p\n",
           static_cast<void *>(instance));
}
