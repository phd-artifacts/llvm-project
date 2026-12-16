//===------- event_system.h - Concurrent MPI communication ------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains the declarations of the MPI Event System used by the MPI
// target.
//
//===----------------------------------------------------------------------===//

#ifndef _MPI_PROXY_EVENT_SYSTEM_H_
#define _MPI_PROXY_EVENT_SYSTEM_H_

#include <atomic>
#include <cassert>
#include <chrono>
#include <concepts>
#include <condition_variable>
#include <coroutine>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <thread>
#include <type_traits>
#include <utility>

#define MPICH_SKIP_MPICXX
#include <mpi.h>

#include "TaskIoFootprint.h"
#include "llvm/ADT/SmallVector.h"

#include "ompfile_trace.h"

#include "Shared/APITypes.h"
#include "Shared/EnvironmentVar.h"
#include "Shared/Utils.h"

/// External forward declarations.
struct __tgt_device_image;
struct ProxyDevice;

/// Template helper for generating llvm::Error instances from events.
template <typename... ArgsTy>
static llvm::Error createError(const char *ErrFmt, ArgsTy... Args) {
  return llvm::createStringError(llvm::inconvertibleErrorCode(), ErrFmt,
                                 Args...);
}

inline bool ompfileSerializeMPICallsEnabled() {
  static const bool Enabled = []() {
    const char *Env = std::getenv("LIBOMPFILE_MPI_SERIALIZE");
    return !(Env && Env[0] == '0' && Env[1] == '\0');
  }();
  return Enabled;
}

inline std::timed_mutex &ompfileMPICallMutex() {
  static std::timed_mutex M;
  return M;
}

/// A wait for the MPI call lock shorter than this is not traced.
inline constexpr std::chrono::microseconds OmpfileMPILockWaitTraceThreshold{100};

/// Serializes one MPI call against every other MPI call in the process when
/// LIBOMPFILE_MPI_SERIALIZE is on (the default).
///
/// Invariant: only NON-BLOCKING MPI calls go through this lock (MPI_Isend,
/// MPI_Irecv, MPI_Testany, MPI_Improbe, and the matched MPI_Mrecv on the gate
/// thread, which completes as soon as it is called). A blocking call that
/// needs the peer to act — MPI_Send, MPI_Recv — must never be made while
/// holding it: a rendezvous-sized transfer then blocks inside the lock, and the
/// threads that would make the progress calls to complete it need the same
/// lock. With two proxies each writing a file the other owns, that deadlocks
/// both processes (docs/known-issues.md, "The process-wide MPI serialization
/// mutex deadlocks..."). The blocking helpers in EventSystemOmpFile.cpp
/// therefore call MPI directly; the runtime negotiates MPI_THREAD_MULTIPLE,
/// and concurrent events already run on distinct (communicator, tag) pairs.
///
/// Only a wait longer than OmpfileMPILockWaitTraceThreshold is traced, as an
/// "mpi-lock-wait" range that opens once the threshold has passed (so its width
/// understates the wait by that much). A stuck process still shows every waiter
/// as an open range. Short waits are the norm and must not be traced: the
/// origin's polling threads contend for this lock on almost every resume, 2.5
/// million times in a 15 s rtm run with a 0.4 us median and a 268 us maximum
/// (job 828), and a range per contended acquisition made the app rank's nsys
/// session grow by gigabytes.
template <typename FnTy>
inline decltype(auto) ompfileWithMPICallLock(FnTy &&Fn) {
  if (!ompfileSerializeMPICallsEnabled())
    return std::forward<FnTy>(Fn)();

  std::timed_mutex &M = ompfileMPICallMutex();
  if constexpr (ompfile::trace::Enabled) {
    if (!M.try_lock_for(OmpfileMPILockWaitTraceThreshold)) {
      ompfile::trace::Scope Wait(ompfile::trace::Domain::MPP, "mpi-lock-wait",
                                 ompfile::trace::Color::Wait);
      M.lock();
    }
  } else {
    M.lock();
  }
  std::lock_guard<std::timed_mutex> Lock(M, std::adopt_lock);
  return std::forward<FnTy>(Fn)();
}

/// The event type (type of action it will performed).
///
/// Enumerates the available events. Each enum item should be accompanied by an
/// event class derived from BaseEvent. All the events are executed at a remote
/// MPI process target by the event.
enum class EventTypeTy : unsigned int {
  // Remote device management
  RETRIEVE_NUM_DEVICES, // Receives the number of devices from a remote process.
  INIT_DEVICE,          // Init Remote device
  INIT_RECORD_REPLAY,   // Initializes the record and replay mechanism.
  IS_PLUGIN_COMPATIBLE, // Check if the Image can be executed by the remote
                        // plugin.
  IS_DEVICE_COMPATIBLE, // Check if the Image can be executed by a device in the
                        // remote plugin.
  IS_DATA_EXCHANGABLE,  // Check if the plugin supports exchanging data.
  LOAD_BINARY,          // Transmits the binary descriptor to all workers
  GET_GLOBAL,           // Look up a global symbol in the given binary
  GET_FUNCTION,         // Look up a kernel function in the given binary.
  SYNCHRONIZE,          // Sync all events in the device.
  INIT_ASYNC_INFO,
  INIT_DEVICE_INFO,
  QUERY_ASYNC,
  PRINT_DEVICE_INFO,
  DATA_LOCK,
  DATA_UNLOCK,
  DATA_NOTIFY_MAPPED,
  DATA_NOTIFY_UNMAPPED,

  // Memory management.
  ALLOC = 18, // Allocates a buffer at the remote process.
  DELETE, // Deletes a buffer at the remote process.

  // Data movement.
  SUBMIT,         // Sends a buffer data to a remote process.
  RETRIEVE,       // Receives a buffer data from a remote process.
  LOCAL_EXCHANGE, // Data exchange between two devices in one remote process.
  EXCHANGE_SRC, // SRC side of the exchange event between two remote processes.
  EXCHANGE_DST, // DST side of the exchange event between two remote processes.

  // Target region execution.
  LAUNCH_KERNEL, // Executes a target region at the remote process.

  // OMPFile shim events.
  OMPFILE_PING, // No-op event used to validate the MPP path.
  OMPFILE_OPEN, // Open a file on the remote worker.
  OMPFILE_CLOSE, // Close a file on the remote worker.
  OMPFILE_PREAD, // Read from a file on the remote worker.
  OMPFILE_PWRITE, // Write to a file on the remote worker.
  OMPFILE_SCHED_REQUEST, // Scheduler request (client -> scheduler).
  OMPFILE_SCHED_REQUEST_BATCH, // Batch scheduler request (client -> scheduler).
  // 33 is reserved: it was OMPFILE_SCHED_PLAN, which nothing ever sent
  // (removed Oct 2026). Do not reuse it.

  // Local event used to wait on other events.
  SYNC = 34,
  // 36 is reserved: it was OMPFILE_STAGE_INVALIDATE (removed Oct 2026).
  // Never reuse it.
  OMPFILE_PREAD_NO_STAGE = 37, // Read from a proxy while bypassing staging.
  OMPFILE_FRESHNESS_QUERY = 38, // Query freshness decision from headnode.
  // 39 and 40 are reserved: they were OMPFILE_PROXY_COPY_TILE and
  // OMPFILE_FRESHNESS_MARK_FRESH (removed Oct 2026, no production sender).
  // Never reuse them.
  OMPFILE_FRESHNESS_WRITE_COMMIT = 41, // Report a successful tile write.
  OMPFILE_FLUSH_DIRTY_TILE = 42, // Flush dirty tile metadata on headnode.
  OMPFILE_DIRTY_OWNER_PREAD = 43, // Read dirty staged bytes from owner proxy.
  OMPFILE_DIRTY_OWNER_QUERY = 44, // Classify dirty staged bytes without reading.
  OMPFILE_DIRTY_OWNER_PREAD_BATCH = 45, // Batched dirty staged reads.
  OMPFILE_IO_TASK = 46, // A scheduler-inserted file I/O task (io_tasks.cpp).

  // Internal event system commands.
  EXIT = 35, // Stops the event system execution at the remote process.

  // Scheduler range (64+, proposed to OMPC). GET_DEVICE_TYPE came from OMPC
  // inserted after DATA_NOTIFY_UNMAPPED, which shifted every later value and
  // made OMPFILE_SCHED_REQUEST_BATCH collide with SYNC = 34; an explicit value
  // keeps the core and OMPFILE wire values where they are.
  GET_DEVICE_TYPE = 64, // Query the remote device's type (CPU/GPU).
  // Vendor device library execution (FFT, BLAS/LAPACK; Shared/DeviceLibCalls.h)
  // ported from the OMPC device-lib branch. Pinned in the 64+ range for the
  // same reason as GET_DEVICE_TYPE: an implicit value after LAUNCH_KERNEL
  // would shift SYNC and the OMPFILE wire values.
  DEVICE_LIB_CALL = 65, // Executes a device library call at the remote process.
};

static_assert(static_cast<unsigned int>(EventTypeTy::ALLOC) == 18);
static_assert(static_cast<unsigned int>(EventTypeTy::LAUNCH_KERNEL) == 25);
static_assert(static_cast<unsigned int>(EventTypeTy::GET_DEVICE_TYPE) == 64);
static_assert(static_cast<unsigned int>(EventTypeTy::DEVICE_LIB_CALL) == 65);
static_assert(static_cast<unsigned int>(EventTypeTy::OMPFILE_SCHED_REQUEST) ==
              31);
static_assert(
    static_cast<unsigned int>(EventTypeTy::OMPFILE_SCHED_REQUEST_BATCH) == 32);
// 33: reserved (formerly OMPFILE_SCHED_PLAN); SYNC below stays pinned at 34.
static_assert(static_cast<unsigned int>(EventTypeTy::SYNC) == 34);
static_assert(static_cast<unsigned int>(EventTypeTy::EXIT) == 35);
// 36: reserved (formerly OMPFILE_STAGE_INVALIDATE).
static_assert(static_cast<unsigned int>(EventTypeTy::OMPFILE_PREAD_NO_STAGE) ==
              37);
static_assert(static_cast<unsigned int>(EventTypeTy::OMPFILE_FRESHNESS_QUERY) ==
              38);
// 39, 40: reserved (formerly OMPFILE_PROXY_COPY_TILE / _FRESHNESS_MARK_FRESH).
static_assert(
    static_cast<unsigned int>(EventTypeTy::OMPFILE_FRESHNESS_WRITE_COMMIT) ==
    41);
static_assert(static_cast<unsigned int>(EventTypeTy::OMPFILE_FLUSH_DIRTY_TILE) ==
              42);
static_assert(static_cast<unsigned int>(EventTypeTy::OMPFILE_IO_TASK) == 46);
static_assert(static_cast<unsigned int>(EventTypeTy::OMPFILE_DIRTY_OWNER_PREAD) ==
              43);
static_assert(static_cast<unsigned int>(EventTypeTy::OMPFILE_DIRTY_OWNER_QUERY) ==
              44);
static_assert(
    static_cast<unsigned int>(EventTypeTy::OMPFILE_DIRTY_OWNER_PREAD_BATCH) ==
    45);

std::string EventTypeToString(EventTypeTy eventType);
/// Same names, no allocation: for hot paths such as trace range labels.
const char *eventTypeName(EventTypeTy eventType);

// Aggregate local-clock phase durations, never cross-process timestamps.
// Disabled unless OMPTARGET_MPI_TRANSFER_STATS=1. No MPI in destruction.
struct RetrieveTimingTy {
  bool Enabled;
  bool Proxy;
  uint64_t PreviousUs = 0;
  uint64_t Durations[3] = {};
  unsigned Phases = 0;
  explicit RetrieveTimingTy(bool IsProxy);
  void mark(unsigned Phase);
  ~RetrieveTimingTy();
};

/// Coroutine events
///
/// Return object for the event system coroutines. This class works as an
/// external handle for the coroutine execution, allowing anyone to: query for
/// the coroutine completion, resume the coroutine and check its state.
/// Moreover, this class allows for coroutines to be chainable, meaning a
/// coroutine function may wait on the completion of another one by using the
/// co_await operator, all through a single external handle.
struct EventTy {
  /// Internal event handle to access C++ coroutine states.
  struct promise_type;
  using CoHandleTy = std::coroutine_handle<promise_type>;
  std::shared_ptr<void> HandlePtr;

  /// Polling rate period (us) used by event handlers.
  IntEnvar EventPollingRate;

  /// EventType
  EventTypeTy EventType;

  /// Internal (and required) promise type. Allows for customization of the
  /// coroutines behavior and to store custom data inside the coroutine itself.
  struct promise_type {
    /// Coroutines are chained as a reverse linked-list. The most-recent
    /// coroutine in a chain points to the previous one and so on, until the
    /// root (and first) coroutine, which then points to the most-recent one.
    /// The root always refers to the coroutine stored in the external handle,
    /// the only handle an external user have access to.
    CoHandleTy PrevHandle;
    CoHandleTy RootHandle;

    /// Indicates if the coroutine was completed successfully. Contains the
    /// appropriate error otherwise.
    std::optional<llvm::Error> CoroutineError;
    /// Proxy-side timing (OMPTARGET_MPI_PROXY_EVENT_STATS): when the gate
    /// thread created the event, when a handler first resumed it, and how
    /// many resumes it took. Zero and unused unless the proxy fills them.
    uint64_t StatCreatedUs = 0;
    uint64_t StatFirstResumeUs = 0;
    uint32_t StatResumes = 0;
    /// NVTX range id for this event's lifetime (ompfile_trace.h). An explicit
    /// id rather than push/pop because a proxy event is resumed by whichever
    /// handler pops it next, so its lifetime crosses threads. Zero and unused
    /// unless the proxy gate starts one; the handler ends it on completion and
    /// the destructor ends it if the event dies first (teardown, stopped queue).
    uint64_t TraceRangeId = 0;

    promise_type() : CoroutineError(std::nullopt) {
      PrevHandle = RootHandle = CoHandleTy::from_promise(*this);
    }
    ~promise_type() {
      ompfile::trace::rangeEnd(ompfile::trace::Domain::MPP, TraceRangeId);
    }

    /// Event coroutines should always suspend upon creation and finalization.
    std::suspend_always initial_suspend() { return {}; }
    std::suspend_always final_suspend() noexcept { return {}; }

    /// Coroutines should return llvm::Error::success() or an appropriate error
    /// message.
    void return_value(llvm::Error &&GivenError) noexcept {
      if (GivenError) {
        CoroutineError = std::move(GivenError);
      } else {
        llvm::consumeError(std::move(GivenError));
        CoroutineError = std::nullopt;
      }
    }

    /// Any unhandled exception should create an externally visible error.
    void unhandled_exception() {
      assert(std::uncaught_exceptions() > 0 &&
             "Function should only be called if an uncaught exception is "
             "generated inside the coroutine");
      CoroutineError = createError("Event generated an unhandled exception");
    }

    /// Returns the external coroutine handle from the promise object.
    EventTy get_return_object() {
      void *HandlePtr = CoHandleTy::from_promise(*this).address();
      return {
          std::shared_ptr<void>(HandlePtr,
                                [](void *HandlePtr) {
                                  assert(HandlePtr);
                                  CoHandleTy::from_address(HandlePtr).destroy();
                                }),
          IntEnvar("OMPTARGET_EVENT_POLLING_RATE", 0), EventTypeTy::SYNC};
    }
  };

  /// Returns the external coroutine handle from the event.
  CoHandleTy getHandle() const {
    return CoHandleTy::from_address(HandlePtr.get());
  }

  /// Set Event Type
  void setEventType(EventTypeTy EType) { EventType = EType; }

  /// Get the Event Type
  EventTypeTy getEventType() const { return EventType; }

  /// Execution handling.
  /// Resume the coroutine execution up until the next suspension point.
  void resume();

  /// Blocks the caller thread until the coroutine is completed.
  void wait();

  /// Advance the coroutine execution up until the next suspension point
  /// and make the caller thread wait for `EVENT_POLLING_RATE`us for the next
  /// Check
  void advance();

  /// Checks if the coroutine is completed or not.
  bool done() const;

  /// Coroutine state handling.
  /// Checks if the coroutine is valid.
  bool empty() const;

  /// Get the returned error from the coroutine.
  llvm::Error getError();

  /// EventTy instances are also awaitables. This means one can link multiple
  /// EventTy together by calling the co_await operator on one another. For this
  /// to work, EventTy must implement the following three functions.
  ///
  /// Called on the new coroutine before suspending the current one on co_await.
  /// If returns true, the new coroutine is already completed, thus it should
  /// not be linked against the current one and the current coroutine can
  /// continue without suspending.
  bool await_ready() { return getHandle().done(); }

  /// Called on the new coroutine when the current one is suspended. It is
  /// responsible for chaining coroutines together.
  void await_suspend(CoHandleTy SuspendedHandle) {
    auto Handle = getHandle();
    auto &CurrPromise = Handle.promise();
    auto &SuspendedPromise = SuspendedHandle.promise();
    auto &RootPromise = SuspendedPromise.RootHandle.promise();

    CurrPromise.PrevHandle = SuspendedHandle;
    CurrPromise.RootHandle = SuspendedPromise.RootHandle;

    RootPromise.PrevHandle = Handle;
  }

  /// Called on the new coroutine when the current one is resumed. Used to
  /// return errors when co_awaiting on other EventTy.
  llvm::Error await_resume() {
    auto &Error = getHandle().promise().CoroutineError;

    if (Error) {
      llvm::Error Result = std::move(*Error);
      Error.reset();
      return Result;
    }

    return llvm::Error::success();
  }
};

/// Coroutine like manager for many non-blocking MPI calls. Allows for coroutine
/// to co_await on the registered MPI requests.
class MPIRequestManagerTy {
  /// Target specification for the MPI messages.
  const MPI_Comm Comm;
  const int Tag;
  /// Pending MPI requests.
  llvm::SmallVector<MPI_Request> Requests;
  /// First MPI API error seen while creating pending requests.
  int PendingMPIError = MPI_SUCCESS;
  /// Maximum buffer Size to use during data transfer.
  Int64Envar MPIFragmentSize;

public:
  /// Target peer to send and receive messages
  int OtherRank;

  /// Target device in OtherRank
  int DeviceId;

  int EventType;

  MPIRequestManagerTy(MPI_Comm Comm, int Tag, int OtherRank, int DeviceId,
                      llvm::SmallVector<MPI_Request> InitialRequests =
                          {}) // TODO: Change to initializer_list
      : Comm(Comm), Tag(Tag), Requests(std::move(InitialRequests)),
        MPIFragmentSize("OMPTARGET_MPI_FRAGMENT_SIZE", 100e6),
        OtherRank(OtherRank), DeviceId(DeviceId), EventType(-1) {}

  /// This class should not be copied.
  MPIRequestManagerTy(const MPIRequestManagerTy &) = delete;
  MPIRequestManagerTy &operator=(const MPIRequestManagerTy &) = delete;

  MPIRequestManagerTy(MPIRequestManagerTy &&Other) noexcept
      : Comm(Other.Comm), Tag(Other.Tag), Requests(std::move(Other.Requests)),
        PendingMPIError(Other.PendingMPIError),
        MPIFragmentSize(Other.MPIFragmentSize), OtherRank(Other.OtherRank),
        DeviceId(Other.DeviceId), EventType(Other.EventType) {
    Other.Requests = {};
    Other.PendingMPIError = MPI_SUCCESS;
  }

  MPIRequestManagerTy &operator=(MPIRequestManagerTy &&Other) = delete;

  ~MPIRequestManagerTy();

  /// Sends a buffer of given datatype items with determined size to target.
  void send(const void *Buffer, int Size, MPI_Datatype Datatype);

  /// Sends a buffer on this event's reserved tag plus TagOffset.
  void sendTagged(const void *Buffer, int Size, MPI_Datatype Datatype,
                  int TagOffset);

  /// Sends a message to target using a blocking MPI call.
  llvm::Error sendBlocking(const void *Buffer, int Size, MPI_Datatype Datatype);

  /// Send a buffer with determined size to target in batchs.
  void sendInBatchs(void *Buffer, int64_t Size);

  /// Send a fragmented buffer on this event's reserved tag plus TagOffset.
  void sendInBatchsTagged(void *Buffer, int64_t Size, int TagOffset);

  /// Sends a buffer with determined size to target using blocking MPI calls.
  llvm::Error sendInBatchsBlocking(const void *Buffer, uint64_t Size);

  /// Receives a buffer of given datatype items with determined size from
  /// target.
  void receive(void *Buffer, int Size, MPI_Datatype Datatype);

  /// Receives a buffer on this event's reserved tag plus TagOffset.
  void receiveTagged(void *Buffer, int Size, MPI_Datatype Datatype,
                     int TagOffset);

  /// Receives a message from target using a blocking MPI call.
  llvm::Error receiveBlocking(void *Buffer, int Size, MPI_Datatype Datatype);

  /// Receives a buffer with determined size from target in batchs.
  void receiveInBatchs(void *Buffer, int64_t Size);

  /// Receives a fragmented buffer on this event's reserved tag plus TagOffset.
  void receiveInBatchsTagged(void *Buffer, int64_t Size, int TagOffset);

  /// Receives a buffer with determined size from target using blocking MPI
  /// calls. This is used for payload paths that need to avoid coroutine-owned
  /// non-blocking receive state.
  llvm::Error receiveInBatchsBlocking(void *Buffer, int64_t Size);

  /// Coroutine that waits on all internal pending requests.
  EventTy wait();
};

EventTy operator co_await(MPIRequestManagerTy &RequestManager);

/// Data handle for host buffers in event. It keeps the host data even if the
/// original buffer is deallocated before the event happens.
using EventDataHandleTy = std::shared_ptr<void>;

/// Index Pair used to identify the remote device
using RemoteDeviceId = std::pair<int32_t, int32_t>;

/// Routines to alloc/dealloc pinned host memory.
///
/// Allocate \p Size of host memory and returns its ptr.
void *memAllocHost(int64_t Size);

/// Deallocate the host memory pointered by \p HstPrt.
int memFreeHost(void *HstPtr);

/// Coroutine events created at the origin rank of the event.
namespace OriginEvents {

EventTy retrieveNumDevices(MPIRequestManagerTy RequestManager,
                           int32_t *NumDevices);
EventTy isPluginCompatible(MPIRequestManagerTy RequestManager,
                           __tgt_device_image *Image, bool *QueryResult);
EventTy isDeviceCompatible(MPIRequestManagerTy RequestManager,
                           __tgt_device_image *Image, bool *QueryResult);
EventTy initDevice(MPIRequestManagerTy RequestManager, void **DevicePtr);
EventTy initRecordReplay(MPIRequestManagerTy RequestManager, int64_t MemorySize,
                         void *VAddr, bool IsRecord, bool SaveOutput,
                         uint64_t *ReqPtrArgOffset);
EventTy isDataExchangable(MPIRequestManagerTy RequestManager,
                          int32_t DstDeviceId, bool *QueryResult);
EventTy allocateBuffer(MPIRequestManagerTy RequestManager, int64_t Size,
                       int32_t Kind, void **Buffer);
EventTy deleteBuffer(MPIRequestManagerTy RequestManager, void *Buffer,
                     int32_t Kind);
EventTy submit(MPIRequestManagerTy RequestManager, void *TgtPtr, void *HstPtr,
               int64_t Size, __tgt_async_info *AsyncInfoPtr);
EventTy retrieve(MPIRequestManagerTy RequestManager, int64_t Size, void *HstPtr,
                 void *TgtPtr, __tgt_async_info *AsyncInfoPtr);
EventTy localExchange(MPIRequestManagerTy RequestManager, void *SrcPtr,
                      int DstDeviceId, void *DstPtr, int64_t Size,
                      __tgt_async_info *AsyncInfoPtr);
EventTy exchange(MPIRequestManagerTy RequestManager, int SrcRank,
                 const void *OrgBuffer, int DstRank, void *DstBuffer,
                 int64_t Size, __tgt_async_info *AsyncInfoPtr);
EventTy synchronize(MPIRequestManagerTy RequestManager,
                    __tgt_async_info *AsyncInfoPtr);
EventTy sync(EventTy Event);
EventTy loadBinary(MPIRequestManagerTy RequestManager,
                   const __tgt_device_image *Image,
                   __tgt_device_binary *Binary);
EventTy getGlobal(MPIRequestManagerTy RequestManager,
                  __tgt_device_binary Binary, uint64_t Size, const char *Name,
                  void **DevicePtr);
EventTy getFunction(MPIRequestManagerTy RequestManager,
                    __tgt_device_binary Binary, const char *Name,
                    void **KernelPtr);
EventTy getDeviceType(MPIRequestManagerTy RequestManager,
                      DeviceType *QueryResult);
EventTy launchKernel(MPIRequestManagerTy RequestManager, void *TgtEntryPtr,
                     EventDataHandleTy TgtArgs, EventDataHandleTy TgtOffsets,
                     EventDataHandleTy KernelArgsHandle,
                     __tgt_async_info *AsyncInfoPtr,
                     TaskIoHeaderTy *TaskIoHeader,
                     std::vector<TaskIoEntryTy> *TaskIoEntries);
EventTy deviceLibCall(MPIRequestManagerTy RequestManager, uint32_t LibId,
                      uint32_t CallId, EventDataHandleTy Payload,
                      uint64_t PayloadSize, EventDataHandleTy Result,
                      uint64_t ResultSize);
EventTy initAsyncInfo(MPIRequestManagerTy RequestManager,
                      __tgt_async_info **AsyncInfoPtr);
EventTy initDeviceInfo(MPIRequestManagerTy RequestManager,
                       __tgt_device_info *DeviceInfo);
EventTy queryAsync(MPIRequestManagerTy RequestManager,
                   __tgt_async_info *AsyncInfoPtr);
EventTy printDeviceInfo(MPIRequestManagerTy RequestManager);
EventTy dataLock(MPIRequestManagerTy RequestManager, void *Ptr, int64_t Size,
                 void **LockedPtr);
EventTy dataUnlock(MPIRequestManagerTy RequestManager, void *Ptr);
EventTy dataNotifyMapped(MPIRequestManagerTy RequestManager, void *HstPtr,
                         int64_t Size);
EventTy dataNotifyUnmapped(MPIRequestManagerTy RequestManager, void *HstPtr);
EventTy exit(MPIRequestManagerTy RequestManager);

} // namespace OriginEvents

/// Event Queue
///
/// Event queue for received events.
class EventQueue {
private:
  /// Base internal queue.
  std::queue<EventTy> Queue;
  /// Base queue sync mutex.
  std::mutex QueueMtx;

  /// Conditional variables to block popping on an empty queue.
  std::condition_variable_any CanPopCv;

public:
  /// Event Queue default constructor.
  EventQueue();

  /// Gets current queue size.
  size_t size();

  /// Push an event to the queue, resizing it when needed.
  void push(EventTy &&Event);

  /// Pops an event from the queue, waiting if the queue is empty. When stopped,
  /// returns a nullptr event.
  EventTy pop(std::stop_token &Stop);
};

/// Event System
///
/// MPI tags used in control messages.
///
/// Special tags values used to send control messages between event systems of
/// different processes. When adding new tags, please summarize the tag usage
/// with a side comment as done below.
enum class ControlTagsTy : int {
  EVENT_REQUEST = 0, // Used by event handlers to receive new event requests.
  FIRST_EVENT        // Tag used by the first event. Must always be placed last.
};

/// Event system execution state.
///
/// Describes the event system state through the program.
enum class EventSystemStateTy {
  CREATED,     // ES was created but it is not ready to send or receive new
               // events.
  INITIALIZED, // ES was initialized alongside internal MPI states. It is ready
               // to send new events, but not receive them.
  RUNNING,     // ES is running and ready to receive new events.
  EXITED,      // ES was stopped.
  FINALIZED    // ES was finalized and cannot run anything else.
};

/// The distributed event system.
class EventSystemTy {
  /// MPI definitions.
  /// The largest MPI tag allowed by its implementation.
  int32_t MPITagMaxValue = 0;

  /// Communicator used by the gate thread and base communicator for the event
  /// system.
  MPI_Comm GateThreadComm = MPI_COMM_NULL;

  /// Communicator pool distributed over the events. Many MPI implementations
  /// allow for better network hardware parallelism when unrelated MPI messages
  /// are exchanged over distinct communicators. Thus this pool will be given in
  /// a round-robin fashion to each newly created event to better utilize the
  /// hardware capabilities.
  llvm::SmallVector<MPI_Comm> EventCommPool{};

  /// Number of process used by the event system.
  int WorldSize = -1;

  /// The local rank of the current instance.
  int LocalRank = -1;

  /// Number of events created by the current instance so far. This is used to
  /// generate unique MPI tags for each event.
  std::atomic<int> EventCounter{0};

  /// Event queues between the local gate thread and the event handlers. This
  /// comment is the plugin's scheduling policy:
  ///
  /// - Exec: LAUNCH_KERNEL and DEVICE_LIB_CALL. Long-running execution must
  ///   not block data transfers or file I/O; a device library call runs the
  ///   vendor library synchronously on the handler thread (it waits for the
  ///   device), so it belongs here and not on the non-blocking data pool.
  /// - Io: every type isFileIoEvent() (EventSystemOmpFile.h) accepts. File I/O
  ///   has its own queue and pool so it never occupies the kernel pool and so
  ///   it can be scheduled as a domain of its own. A handler here blocks in
  ///   EventTy::wait() on one kind of path only: the headnode coherence round
  ///   trips (ProxyOmpFile::freshnessQueryOnHeadnode /
  ///   freshnessWriteCommitOnHeadnode / completeDirtyFlushOnHeadnode, also via
  ///   completeDerivedTileFlushesOnHeadnode) that the stage read/write/flush
  ///   paths make under write-back staging on a rank other than the headnode.
  ///   The owner-forwarding helpers (openOnRank / preadOnRank / pwriteOnRank /
  ///   closeOnRank) wait too, but only on kernel threads through the mpp*
  ///   bridges, never on an io handler. The pool defaults to more than one
  ///   thread (OMPTARGET_NUM_IO_EVENT_HANDLERS=4) as a margin for those
  ///   coherence waits; turning them into co_await is what would let it go
  ///   back to one.
  /// - Data: everything else, which is all done in a non-blocking fashion.
  EventQueue ExecEventQueue{};
  EventQueue DataEventQueue{};
  EventQueue IoEventQueue{};

  /// Event System execution state.
  std::atomic<EventSystemStateTy> EventSystemState{};

  /// Number of communicators to be spawned and distributed for the events.
  /// Allows for parallel use of network resources.
  Int64Envar NumMPIComms;

  /// True when the event system called MPI_Init_thread itself and therefore
  /// owns MPI_Finalize during teardown.
  bool OwnsMPIInitialization = false;

private:
  /// Creates a new logical event id for a new event. The logical id is carried
  /// in the control notification and mapped to a physical (communicator, MPI
  /// tag) pair by getNewEventComm/getEventMPITag. This lets the communicator
  /// pool extend the usable event id space instead of reusing the same physical
  /// MPI tag as soon as MPI_TAG_UB is reached.
  int createNewEventTag();

  /// Maps a logical event id to the physical MPI tag used on its event
  /// communicator. The ORIGIN rank is folded into the mapping because every
  /// process draws event ids from its own local counter: two processes running
  /// similar event sequences otherwise derive identical tags, and concurrent
  /// events between the same rank pair in opposite roles (i->j and j->i) then
  /// share a (source, tag, comm) stream, letting MPI match a large payload
  /// frame into a small header Irecv ("Message truncated", see the two-phase
  /// concurrent-read flake). Origin = the event creator's rank: the creator
  /// passes its own LocalRank; the destination passes the notification's
  /// MPI_SOURCE, so both sides agree.
  int getEventMPITag(int EventId, int OriginRank) const;

  /// Gets a comm for a new event from the comm pool. Must use the same
  /// (EventId, OriginRank) mapping as getEventMPITag.
  MPI_Comm &getNewEventComm(int EventId, int OriginRank);

  /// Creates a local MPI context containing a exclusive comm for the gate
  /// thread, and a comm pool to be used internally by the events. It also
  /// acquires the local MPI process description.
  bool createLocalMPIContext();

  /// Destroy the local MPI context and all of its comms.
  bool destroyLocalMPIContext();

public:
  int getLocalRank() const { return LocalRank; }
  EventSystemTy();
  ~EventSystemTy();

  bool initialize();
  bool is_initialized();
  bool deinitialize();

  template <class EventFuncTy, typename... ArgsTy>
    requires std::invocable<EventFuncTy, MPIRequestManagerTy, ArgsTy...>
  EventTy NotificationEvent(EventFuncTy EventFunc, EventTypeTy EventType,
                            int DstDeviceID, ArgsTy... Args);

  /// Creates a new event.
  ///
  /// Creates a new event of 'EventClass' type targeting the 'DestRank'. The
  /// 'args' parameters are additional arguments that may be passed to the
  /// EventClass origin constructor.
  ///
  /// /note: since this is a template function, it must be defined in
  /// this header.
  template <class EventFuncTy, typename... ArgsTy>
    requires std::invocable<EventFuncTy, MPIRequestManagerTy, ArgsTy...>
  EventTy createEvent(EventFuncTy EventFunc, EventTypeTy EventType,
                      int DstDeviceID, ArgsTy... Args);

  /// Create a new Exchange event.
  ///
  /// This function notifies \p SrcDevice and \p TargetDevice about the
  /// transfer and creates a host event that waits until the transfer is
  /// completed.
  EventTy createExchangeEvent(int SrcDevice, const void *SrcBuffer,
                              int DstDevice, void *DstBuffer, int64_t Size,
                              __tgt_async_info *AsyncInfo);

  /// Get the number of workers available.
  ///
  /// \return the number of MPI available workers (0 on a worker itself).
  int getNumWorkers() const;

  /// Size of the worker partition regardless of the local role: the ranks
  /// [0, numWorkerRanks()) are proxies on every process. An MPP job is always
  /// one application (origin) rank -- the top one -- over WorldSize - 1
  /// proxies; the runtime owns MPI and applications never see it.
  int numWorkerRanks() const { return WorldSize - 1; }

  /// Check if we are at an application (origin) MPI process.
  ///
  /// \return true if the current MPI process is the origin (rank
  /// WorldSize-1), false on a proxy.
  int isHost() const;

  RemoteDeviceId mapDeviceId(int32_t DeviceId);

  llvm::SmallVector<int> DevicesPerRemote{};

  friend struct ProxyDevice;
  friend struct ProxyOmpFile;
};

template <class EventFuncTy, typename... ArgsTy>
  requires std::invocable<EventFuncTy, MPIRequestManagerTy, ArgsTy...>
EventTy EventSystemTy::NotificationEvent(EventFuncTy EventFunc,
                                         EventTypeTy EventType, int DstDeviceID,
                                         ArgsTy... Args) {
  // Create event MPI request manager.
  const int EventTag = createNewEventTag();
  auto &EventComm = getNewEventComm(EventTag, LocalRank);
  const int MPITag = getEventMPITag(EventTag, LocalRank);

  int32_t RemoteRank = DstDeviceID, RemoteDeviceId = -1;

  if (EventType != EventTypeTy::IS_PLUGIN_COMPATIBLE &&
      EventType != EventTypeTy::RETRIEVE_NUM_DEVICES &&
      EventType != EventTypeTy::EXIT)
    std::tie(RemoteRank, RemoteDeviceId) = mapDeviceId(DstDeviceID);

  // Send new event notification.
  int EventNotificationInfo[] = {static_cast<int>(EventType), EventTag,
                                 RemoteDeviceId};
  MPI_Request NotificationRequest = MPI_REQUEST_NULL;
  int MPIError = ompfileWithMPICallLock([&]() {
    return MPI_Isend(EventNotificationInfo, 3, MPI_INT, RemoteRank,
                     static_cast<int>(ControlTagsTy::EVENT_REQUEST),
                     GateThreadComm, &NotificationRequest);
  });

  if (MPIError != MPI_SUCCESS)
    co_return createError("MPI failed during event notification with error %d",
                          MPIError);

  MPIRequestManagerTy RequestManager(EventComm, MPITag, RemoteRank,
                                     RemoteDeviceId, {NotificationRequest});

  RequestManager.EventType = EventNotificationInfo[0];

  auto Event = EventFunc(std::move(RequestManager), Args...);
  Event.setEventType(EventType);

  co_return (co_await Event);
}

template <class EventFuncTy, typename... ArgsTy>
  requires std::invocable<EventFuncTy, MPIRequestManagerTy, ArgsTy...>
EventTy EventSystemTy::createEvent(EventFuncTy EventFunc, EventTypeTy EventType,
                                   int DstDeviceID, ArgsTy... Args) {
  auto NEvent = NotificationEvent(EventFunc, EventType, DstDeviceID, Args...);
  NEvent.setEventType(EventType);
  return NEvent;
}

#endif // _MPI_PROXY_EVENT_SYSTEM_H_
