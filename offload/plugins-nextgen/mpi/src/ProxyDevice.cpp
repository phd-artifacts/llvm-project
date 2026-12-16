#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>

#include "EventSystem.h"
#include "ProxyEventStats.h"
#include "ProxyOmpFile.h"
#include "RemotePluginManager.h"
#include "Shared/APITypes.h"
#include "Shared/DeviceLibCalls.h"
#include "mpi.h"
#include "ompfile_env.h"
#include "omptarget.h"
#include "llvm/TargetParser/Triple.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

#ifdef OMPT_SUPPORT
#include "OpenMP/OMPT/Callback.h"
#include "omp-tools.h"
extern void llvm::omp::target::ompt::connectLibrary();
#endif

/// Class that holds a stage pointer for data transfer between host and remote
/// device (RAII)
struct PluginDataHandle {
  void *HstPtr;
  uint32_t Plugin;
  uint32_t Device;
  RemotePluginManager *PM;
  PluginDataHandle(RemotePluginManager *PluginManager, uint32_t PluginId,
                   uint32_t DeviceId, uint64_t Size) {
    Device = DeviceId;
    Plugin = PluginId;
    PM = PluginManager;
    // HstPtr = PM->Plugins[Plugin]->data_alloc(Device, Size, nullptr,
    //                                          TARGET_ALLOC_HOST);
    HstPtr = malloc(Size);
  }
  ~PluginDataHandle() {
    // PM->Plugins[Plugin]->data_delete(Device, HstPtr, TARGET_ALLOC_HOST);
    free(HstPtr);
  }
};

struct AsyncInfoHandle {
  std::unique_ptr<__tgt_async_info> AsyncInfoPtr;
  std::mutex AsyncInfoMutex;

  // DMDAS profiling
  std::deque<std::chrono::steady_clock::time_point> KernelLaunchTimes;
  std::deque<double> KernelExecutionTimes;

  AsyncInfoHandle() { AsyncInfoPtr = std::make_unique<__tgt_async_info>(); }
  AsyncInfoHandle(AsyncInfoHandle &&Other) {
    AsyncInfoPtr = std::move(Other.AsyncInfoPtr);
    Other.AsyncInfoPtr = nullptr;
  }
};

/// Event Implementations on Device side.
struct ProxyDevice;
namespace {
/// The proxy whose plugins the ompx_local_device_* exports use.
ProxyDevice *LocalDeviceProxy = nullptr;
} // namespace

struct ProxyDevice {
  ProxyDevice()
      : NumExecEventHandlers("OMPTARGET_NUM_EXEC_EVENT_HANDLERS", 1),
        NumDataEventHandlers("OMPTARGET_NUM_DATA_EVENT_HANDLERS", 1),
        // More than one on purpose: an io handler can block in waitForEvent
        // on a headnode coherence round trip under write-back staging (see the
        // queue policy comment on EventSystemTy::IoEventQueue).
        NumIoEventHandlers("OMPTARGET_NUM_IO_EVENT_HANDLERS", 4),
        EventPollingRate("OMPTARGET_EVENT_POLLING_RATE", 0),
        OmpFile(EventSystem) {
#ifdef OMPT_SUPPORT
    // Initialize OMPT first
    llvm::omp::target::ompt::connectLibrary();
#endif

    EventSystem.initialize();
    PluginManager.init();
    OmpFile.initialize();
    LocalDeviceProxy = this;
  }

  ~ProxyDevice() {
    LocalDeviceProxy = nullptr;
    OmpFile.deinitialize();
    EventSystem.deinitialize();
    PluginManager.deinit();
  }

  void mapDevicesPerRemote() {
    EventSystem.DevicesPerRemote = {};
    for (int PluginId = 0; PluginId < PluginManager.getNumUsedPlugins();
         PluginId++) {
      EventSystem.DevicesPerRemote.emplace_back(
          PluginManager.getNumDevices(PluginId));
    }
  }

  AsyncInfoHandle *MapAsyncInfo(void *HostAsyncInfoPtr, int32_t PluginId,
                                int32_t DeviceId) {
    const std::lock_guard<std::mutex> Lock(TableMutex);

    auto Key = std::make_tuple(HostAsyncInfoPtr, PluginId, DeviceId);
    auto It = AsyncInfoTable.find(Key);

    if (It != AsyncInfoTable.end())
      return It->second;

    auto *Handle =
        AsyncInfoList.emplace_back(std::make_unique<AsyncInfoHandle>()).get();

    AsyncInfoTable.emplace(Key, Handle);
    return Handle;
  }

  EventTy waitAsyncOpEnd(int32_t PluginId, int32_t DeviceId,
                         void *AsyncInfoPtr) {
    auto *TgtAsyncInfo =
        MapAsyncInfo(AsyncInfoPtr, PluginId, DeviceId)->AsyncInfoPtr.get();
    auto *RPCServer =
        PluginManager.Plugins[PluginId]->getDevice(DeviceId).getRPCServer();

    while (TgtAsyncInfo->Queue != nullptr) {
      if (PluginManager.Plugins[PluginId]->query_async(
              DeviceId, TgtAsyncInfo) == OFFLOAD_FAIL)
        co_return createError("Failure to wait AsyncOp\n");

      if (RPCServer)
        RPCServer->Thread->notify();
      co_await std::suspend_always{};
    }

    co_return llvm::Error::success();
  }

  EventTy retrieveNumDevices(MPIRequestManagerTy RequestManager) {
    int32_t NumDevices = PluginManager.getNumDevices();
    RequestManager.send(&NumDevices, 1, MPI_INT);

    co_return (co_await RequestManager);
  }

  EventTy isPluginCompatible(MPIRequestManagerTy RequestManager) {
    __tgt_device_image Image;
    bool QueryResult = false;

    uint64_t Size = 0;

    RequestManager.receive(&Size, 1, MPI_UINT64_T);

    if (auto Err = co_await RequestManager; Err)
      co_return Err;

    Image.ImageStart = memAllocHost(Size);
    RequestManager.receive(Image.ImageStart, Size, MPI_BYTE);

    if (auto Err = co_await RequestManager; Err)
      co_return Err;

    Image.ImageEnd = (void *)((ptrdiff_t)(Image.ImageStart) + Size);

    for (auto &Plugin : PluginManager.Plugins) {
      QueryResult = Plugin->is_plugin_compatible(&Image);
      if (QueryResult)
        break;
    }

    mapDevicesPerRemote();

    memFreeHost(Image.ImageStart);
    RequestManager.send(&QueryResult, sizeof(bool), MPI_BYTE);
    co_return (co_await RequestManager);
  }

  EventTy isDeviceCompatible(MPIRequestManagerTy RequestManager) {
    __tgt_device_image Image;
    bool QueryResult = false;

    uint64_t Size = 0;

    RequestManager.receive(&Size, 1, MPI_UINT64_T);

    if (auto Err = co_await RequestManager; Err)
      co_return Err;

    Image.ImageStart = memAllocHost(Size);
    RequestManager.receive(Image.ImageStart, Size, MPI_BYTE);

    if (auto Err = co_await RequestManager; Err)
      co_return Err;

    Image.ImageEnd = (void *)((ptrdiff_t)(Image.ImageStart) + Size);

    int32_t DeviceId, PluginId;

    std::tie(PluginId, DeviceId) =
        EventSystem.mapDeviceId(RequestManager.DeviceId);

    QueryResult =
        PluginManager.Plugins[PluginId]->is_device_compatible(DeviceId, &Image);

    memFreeHost(Image.ImageStart);
    RequestManager.send(&QueryResult, sizeof(bool), MPI_BYTE);
    co_return (co_await RequestManager);
  }

  EventTy initDevice(MPIRequestManagerTy RequestManager) {
    int32_t DeviceId, PluginId;

    std::tie(PluginId, DeviceId) =
        EventSystem.mapDeviceId(RequestManager.DeviceId);

    // Every origin initializes its devices, so with several origins this
    // event arrives once per origin for the same local device; the device is
    // initialized once and every origin gets the same device pointer.
    if (!PluginManager.Plugins[PluginId]->is_device_initialized(DeviceId))
      PluginManager.Plugins[PluginId]->init_device(DeviceId);

    auto *DevicePtr = &PluginManager.Plugins[PluginId]->getDevice(DeviceId);

    // Event completion notification
    RequestManager.send(&DevicePtr, sizeof(void *), MPI_BYTE);

    co_return (co_await RequestManager);
  }

  EventTy initRecordReplay(MPIRequestManagerTy RequestManager) {
    int64_t MemorySize = 0;
    void *VAddr = nullptr;
    bool IsRecord = false, SaveOutput = false;
    uint64_t ReqPtrArgOffset = 0;

    RequestManager.receive(&MemorySize, 1, MPI_INT64_T);
    RequestManager.receive(&VAddr, sizeof(void *), MPI_BYTE);
    RequestManager.receive(&IsRecord, sizeof(bool), MPI_BYTE);
    RequestManager.receive(&SaveOutput, sizeof(bool), MPI_BYTE);

    if (auto Error = co_await RequestManager; Error)
      co_return Error;

    int32_t DeviceId, PluginId;

    std::tie(PluginId, DeviceId) =
        EventSystem.mapDeviceId(RequestManager.DeviceId);

    PluginManager.Plugins[PluginId]->initialize_record_replay(
        DeviceId, MemorySize, VAddr, IsRecord, SaveOutput, ReqPtrArgOffset);

    RequestManager.send(&ReqPtrArgOffset, 1, MPI_UINT64_T);
    co_return (co_await RequestManager);
  }

  EventTy isDataExchangable(MPIRequestManagerTy RequestManager) {
    int32_t DstDeviceId = 0;
    bool QueryResult = false;
    RequestManager.receive(&DstDeviceId, 1, MPI_INT32_T);

    if (auto Error = co_await RequestManager; Error)
      co_return Error;

    int32_t SrcDeviceId, PluginId;

    std::tie(PluginId, SrcDeviceId) =
        EventSystem.mapDeviceId(RequestManager.DeviceId);

    QueryResult = PluginManager.Plugins[PluginId]->isDataExchangable(
        SrcDeviceId, DstDeviceId);

    RequestManager.send(&QueryResult, sizeof(bool), MPI_BYTE);
    co_return (co_await RequestManager);
  }

  EventTy allocateBuffer(MPIRequestManagerTy RequestManager) {
    int64_t Size = 0;
    int32_t Kind = 0;
    RequestManager.receive(&Size, 1, MPI_INT64_T);
    RequestManager.receive(&Kind, 1, MPI_INT32_T);

    if (auto Error = co_await RequestManager; Error)
      co_return Error;

    int32_t PluginId, DeviceId;

    std::tie(PluginId, DeviceId) =
        EventSystem.mapDeviceId(RequestManager.DeviceId);

    void *Buffer = PluginManager.Plugins[PluginId]->data_alloc(DeviceId, Size,
                                                               nullptr, Kind);

    RequestManager.send(&Buffer, sizeof(void *), MPI_BYTE);

    co_return (co_await RequestManager);
  }

  EventTy deleteBuffer(MPIRequestManagerTy RequestManager) {
    void *Buffer = nullptr;
    int32_t Kind = 0;

    RequestManager.receive(&Buffer, sizeof(void *), MPI_BYTE);
    RequestManager.receive(&Kind, 1, MPI_INT32_T);

    if (auto Error = co_await RequestManager; Error)
      co_return Error;

    int32_t PluginId, DeviceId;

    std::tie(PluginId, DeviceId) =
        EventSystem.mapDeviceId(RequestManager.DeviceId);

    PluginManager.Plugins[PluginId]->data_delete(DeviceId, Buffer, Kind);

    // Event completion notification
    RequestManager.send(nullptr, 0, MPI_BYTE);

    co_return (co_await RequestManager);
  }

  EventTy submit(MPIRequestManagerTy RequestManager) {
    void *TgtPtr = nullptr, *HstAsyncInfoPtr = nullptr;
    int64_t Size = 0;

    RequestManager.receive(&HstAsyncInfoPtr, sizeof(void *), MPI_BYTE);

    if (auto Error = co_await RequestManager; Error)
      co_return Error;

    RequestManager.receive(&TgtPtr, sizeof(void *), MPI_BYTE);
    RequestManager.receive(&Size, 1, MPI_INT64_T);

    if (auto Error = co_await RequestManager; Error)
      co_return Error;

    int32_t PluginId, DeviceId;

    std::tie(PluginId, DeviceId) =
        EventSystem.mapDeviceId(RequestManager.DeviceId);

    PluginDataHandle DataHandler(&PluginManager, PluginId, DeviceId, Size);
    RequestManager.receiveInBatchs(DataHandler.HstPtr, Size);

    if (auto Error = co_await RequestManager; Error)
      co_return Error;

    auto *TgtAsyncInfo = MapAsyncInfo(HstAsyncInfoPtr, PluginId, DeviceId);

    // Issues data transfer on the device
    // Only one call at a time to avoid the
    // risk of overwriting device queues
    {
      std::lock_guard<std::mutex> Lock(TgtAsyncInfo->AsyncInfoMutex);
      PluginManager.Plugins[PluginId]->data_submit_async(
          DeviceId, TgtPtr, DataHandler.HstPtr, Size,
          TgtAsyncInfo->AsyncInfoPtr.get());
    }

    if (auto Error =
            co_await waitAsyncOpEnd(PluginId, DeviceId, HstAsyncInfoPtr);
        Error)
      co_return Error;

    // Event completion notification
    RequestManager.send(nullptr, 0, MPI_BYTE);

    co_return (co_await RequestManager);
  }

  EventTy retrieve(MPIRequestManagerTy RequestManager) {
    RetrieveTimingTy Timing(true);
    void *TgtPtr = nullptr, *HstAsyncInfoPtr = nullptr;
    int64_t Size = 0;
    bool DeviceOpStatus = true;

    RequestManager.receive(&HstAsyncInfoPtr, sizeof(void *), MPI_BYTE);

    // These fields are independent and sent in order on the same MPI tag.
    // Posting them together removes one header-progress dependency without
    // changing the wire format or the device-status/payload error protocol.
    static const bool EarlyHeader = ompfile::env::boolOr(
        "OMPTARGET_MPI_RETRIEVE_EARLY_HEADER", false);
    if (!EarlyHeader) {
      if (auto Error = co_await RequestManager; Error)
        co_return Error;
    }

    RequestManager.receive(&TgtPtr, sizeof(void *), MPI_BYTE);
    RequestManager.receive(&Size, 1, MPI_INT64_T);

    if (auto Error = co_await RequestManager; Error)
      co_return Error;

    Timing.mark(0);
    int32_t PluginId, DeviceId;

    std::tie(PluginId, DeviceId) =
        EventSystem.mapDeviceId(RequestManager.DeviceId);

    PluginDataHandle DataHandler(&PluginManager, PluginId, DeviceId, Size);

    auto *TgtAsyncInfo = MapAsyncInfo(HstAsyncInfoPtr, PluginId, DeviceId);

    {
      std::lock_guard<std::mutex> Lock(TgtAsyncInfo->AsyncInfoMutex);
      PluginManager.Plugins[PluginId]->data_retrieve_async(
          DeviceId, DataHandler.HstPtr, TgtPtr, Size,
          TgtAsyncInfo->AsyncInfoPtr.get());
    }

    if (auto Error =
            co_await waitAsyncOpEnd(PluginId, DeviceId, HstAsyncInfoPtr);
        Error)
      REPORT("Retrieve event failed with msg: %s\n",
             toString(std::move(Error)).data());

    RequestManager.send(&DeviceOpStatus, sizeof(bool), MPI_BYTE);

    if (!DeviceOpStatus)
      co_return (co_await RequestManager);

    Timing.mark(1);
    RequestManager.sendInBatchs(DataHandler.HstPtr, Size);

    // Event completion notification
    RequestManager.send(nullptr, 0, MPI_BYTE);

    auto Error = co_await RequestManager;
    if (!Error)
      Timing.mark(2);
    co_return Error;
  }

  EventTy exchange(MPIRequestManagerTy RequestManager) {
    void *SrcPtr = nullptr, *DstPtr = nullptr;
    int DstDeviceId = 0;
    int64_t Size = 0;
    void *HstAsyncInfoPtr = nullptr;

    RequestManager.receive(&SrcPtr, sizeof(void *), MPI_BYTE);
    RequestManager.receive(&DstDeviceId, 1, MPI_INT);
    RequestManager.receive(&DstPtr, sizeof(void *), MPI_BYTE);
    RequestManager.receive(&Size, 1, MPI_INT64_T);
    RequestManager.receive(&HstAsyncInfoPtr, sizeof(void *), MPI_BYTE);

    if (auto Err = co_await RequestManager; Err)
      co_return Err;

    int32_t PluginId, SrcDeviceId;

    std::tie(PluginId, SrcDeviceId) =
        EventSystem.mapDeviceId(RequestManager.DeviceId);

    auto *TgtAsyncInfo = MapAsyncInfo(HstAsyncInfoPtr, PluginId, SrcDeviceId);

    {
      std::lock_guard<std::mutex> Lock(TgtAsyncInfo->AsyncInfoMutex);
      PluginManager.Plugins[PluginId]->data_exchange_async(
          SrcDeviceId, SrcPtr, DstDeviceId, DstPtr, Size,
          TgtAsyncInfo->AsyncInfoPtr.get());
    }

    RequestManager.send(nullptr, 0, MPI_BYTE);

    co_return (co_await RequestManager);
  }

  EventTy exchangeSrc(MPIRequestManagerTy RequestManager) {
    void *SrcBuffer, *HstAsyncInfoPtr = nullptr;
    int64_t Size;
    int DstRank;

    // Save head node rank
    int HeadNodeRank = RequestManager.OtherRank;

    RequestManager.receive(&SrcBuffer, sizeof(void *), MPI_BYTE);
    RequestManager.receive(&Size, 1, MPI_INT64_T);
    RequestManager.receive(&DstRank, 1, MPI_INT);
    RequestManager.receive(&HstAsyncInfoPtr, sizeof(void *), MPI_BYTE);

    if (auto Error = co_await RequestManager; Error)
      co_return Error;

    int32_t PluginId, DeviceId;

    std::tie(PluginId, DeviceId) =
        EventSystem.mapDeviceId(RequestManager.DeviceId);

    PluginDataHandle DataHandler(&PluginManager, PluginId, DeviceId, Size);

    auto *TgtAsyncInfo = MapAsyncInfo(HstAsyncInfoPtr, PluginId, DeviceId);

    {
      std::lock_guard<std::mutex> Lock(TgtAsyncInfo->AsyncInfoMutex);
      PluginManager.Plugins[PluginId]->data_retrieve_async(
          DeviceId, DataHandler.HstPtr, SrcBuffer, Size,
          TgtAsyncInfo->AsyncInfoPtr.get());
    }

    if (auto Error =
            co_await waitAsyncOpEnd(PluginId, DeviceId, HstAsyncInfoPtr);
        Error)
      co_return Error;

    // Set the Destination Rank in RequestManager
    RequestManager.OtherRank = DstRank;

    // Send buffer to target device
    RequestManager.sendInBatchs(DataHandler.HstPtr, Size);

    if (auto Error = co_await RequestManager; Error)
      co_return Error;

    // Set the HeadNode Rank to send the final notificatin
    RequestManager.OtherRank = HeadNodeRank;

    // Event completion notification
    RequestManager.send(nullptr, 0, MPI_BYTE);

    co_return (co_await RequestManager);
  }

  EventTy exchangeDst(MPIRequestManagerTy RequestManager) {
    void *DstBuffer, *HstAsyncInfoPtr = nullptr;
    int64_t Size;
    // Save head node rank
    int SrcRank, HeadNodeRank = RequestManager.OtherRank;

    RequestManager.receive(&DstBuffer, sizeof(void *), MPI_BYTE);
    RequestManager.receive(&Size, 1, MPI_INT64_T);
    RequestManager.receive(&SrcRank, 1, MPI_INT);
    RequestManager.receive(&HstAsyncInfoPtr, sizeof(void *), MPI_BYTE);

    if (auto Error = co_await RequestManager; Error)
      co_return Error;

    int32_t PluginId, DeviceId;

    std::tie(PluginId, DeviceId) =
        EventSystem.mapDeviceId(RequestManager.DeviceId);

    PluginDataHandle DataHandler(&PluginManager, PluginId, DeviceId, Size);

    // Set the Source Rank in RequestManager
    RequestManager.OtherRank = SrcRank;

    // Receive buffer from the Source device
    RequestManager.receiveInBatchs(DataHandler.HstPtr, Size);

    if (auto Error = co_await RequestManager; Error)
      co_return Error;

    auto *TgtAsyncInfo = MapAsyncInfo(HstAsyncInfoPtr, PluginId, DeviceId);

    {
      std::lock_guard<std::mutex> Lock(TgtAsyncInfo->AsyncInfoMutex);
      PluginManager.Plugins[PluginId]->data_submit_async(
          DeviceId, DstBuffer, DataHandler.HstPtr, Size,
          TgtAsyncInfo->AsyncInfoPtr.get());
    }

    if (auto Error =
            co_await waitAsyncOpEnd(PluginId, DeviceId, HstAsyncInfoPtr);
        Error)
      co_return Error;

    // Set the HeadNode Rank to send the final notificatin
    RequestManager.OtherRank = HeadNodeRank;

    // Event completion notification
    RequestManager.send(nullptr, 0, MPI_BYTE);

    co_return (co_await RequestManager);
  }

  EventTy launchKernel(MPIRequestManagerTy RequestManager) {
    void *TgtEntryPtr = nullptr, *HostAsyncInfoPtr = nullptr;
    KernelArgsTy KernelArgs;

    llvm::SmallVector<void *> TgtArgs;
    llvm::SmallVector<ptrdiff_t> TgtOffsets;

    uint32_t NumArgs = 0;

    RequestManager.receive(&NumArgs, 1, MPI_UINT32_T);
    RequestManager.receive(&HostAsyncInfoPtr, sizeof(void *), MPI_BYTE);

    if (auto Error = co_await RequestManager; Error)
      co_return Error;

    TgtArgs.resize(NumArgs);
    TgtOffsets.resize(NumArgs);

    RequestManager.receive(&TgtEntryPtr, sizeof(void *), MPI_BYTE);
    RequestManager.receive(TgtArgs.data(), NumArgs * sizeof(void *), MPI_BYTE);
    RequestManager.receive(TgtOffsets.data(), NumArgs * sizeof(ptrdiff_t),
                           MPI_BYTE);

    RequestManager.receive(&KernelArgs, sizeof(KernelArgsTy), MPI_BYTE);

    if (auto Error = co_await RequestManager; Error)
      co_return Error;

    int32_t PluginId, DeviceId;

    std::tie(PluginId, DeviceId) =
        EventSystem.mapDeviceId(RequestManager.DeviceId);

    auto *AsyncHandle = MapAsyncInfo(HostAsyncInfoPtr, PluginId, DeviceId);
    auto *TgtAsyncInfo = AsyncHandle->AsyncInfoPtr.get();

    TaskIoCollectorTy TaskIo;

    {
      std::lock_guard<std::mutex> Lock(AsyncHandle->AsyncInfoMutex);

      AsyncHandle->KernelLaunchTimes.push_back(
          std::chrono::steady_clock::now());

      /*printf(
          "PROXY KERNEL START rank=%d async=%p pending=%zu\n",
          EventSystem.getLocalRank(),
          HostAsyncInfoPtr,
          AsyncHandle->KernelLaunchTimes.size());
      fflush(stdout);*/

      TaskIoCollectorTy::ScopeTy TaskIoScope(TaskIo);
      PluginManager.Plugins[PluginId]->launch_kernel(
          DeviceId, TgtEntryPtr, TgtArgs.data(), TgtOffsets.data(), &KernelArgs,
          TgtAsyncInfo);
    }

    // The region's file I/O, for the task graph on the origin.
    const TaskIoHeaderTy TaskIoHeader = TaskIo.header();
    RequestManager.send(&TaskIoHeader, sizeof(TaskIoHeaderTy), MPI_BYTE);
    if (TaskIoHeader.NumEntries > 0)
      RequestManager.send(TaskIo.entries(),
                          TaskIoHeader.NumEntries * sizeof(TaskIoEntryTy),
                          MPI_BYTE);

    // Event completion notification.
    RequestManager.send(nullptr, 0, MPI_BYTE);

    co_return (co_await RequestManager);
  }

  EventTy deviceLibCall(MPIRequestManagerTy RequestManager) {
    uint32_t LibId = 0, CallId = 0;
    uint64_t PayloadSize = 0, ResultSize = 0;
    int32_t Status = 1;

    RequestManager.receive(&LibId, sizeof(uint32_t), MPI_BYTE);
    RequestManager.receive(&CallId, sizeof(uint32_t), MPI_BYTE);
    RequestManager.receive(&PayloadSize, sizeof(uint64_t), MPI_BYTE);
    RequestManager.receive(&ResultSize, sizeof(uint64_t), MPI_BYTE);

    if (auto Error = co_await RequestManager; Error)
      co_return Error;

    // The payload must always be received to keep the origin protocol in
    // sync, even if the call cannot be executed later on.
    void *PayloadBuf = nullptr;
    EventDataHandleTy PayloadHandle;
    // Declared at coroutine scope: the receive below completes after a
    // co_await, so the fallback buffer must outlive this block.
    llvm::SmallVector<char> FallbackPayload;
    if (PayloadSize) {
      PayloadBuf = memAllocHost(PayloadSize);
      if (PayloadBuf) {
        PayloadHandle = EventDataHandleTy(PayloadBuf, &memFreeHost);
      } else {
        // Fall back to a heap buffer so that the payload bytes are drained.
        FallbackPayload.assign(PayloadSize, 0);
        PayloadBuf = FallbackPayload.begin();
        Status = 0;
      }
    }

    if (PayloadSize)
      RequestManager.receive(PayloadBuf, PayloadSize, MPI_BYTE);

    if (auto Error = co_await RequestManager; Error)
      co_return Error;

    int32_t PluginId, DeviceId;
    std::tie(PluginId, DeviceId) =
        EventSystem.mapDeviceId(RequestManager.DeviceId);

    // Buffer for the call result, if any.
    void *ResultBuf = nullptr;
    EventDataHandleTy ResultHandle;
    llvm::SmallVector<char> FallbackResult;
    if (ResultSize) {
      ResultBuf = memAllocHost(ResultSize);
      if (ResultBuf) {
        ResultHandle = EventDataHandleTy(ResultBuf, &memFreeHost);
      } else {
        Status = 0;
        FallbackResult.assign(ResultSize, 0);
        ResultBuf = FallbackResult.begin();
      }
    }

    if (Status) {
      // Executes the call on the local plugin. Since no async info is
      // provided, the local device synchronizes before returning.
      int32_t Rc = PluginManager.Plugins[PluginId]->device_lib_call(
          DeviceId, static_cast<DeviceLibIdTy>(LibId), CallId, PayloadBuf,
          PayloadSize, ResultBuf, ResultSize, /*AsyncInfoPtr=*/nullptr);
      // The origin uses the boolean convention of the other events:
      // 1 = success, 0 = failure.
      Status = (Rc == OFFLOAD_SUCCESS) ? 1 : 0;
    }

    // The result bytes are always sent when expected so that the origin
    // protocol stays in sync, zero-filled if the call failed.
    if (Status == 0 && ResultBuf)
      std::memset(ResultBuf, 0, ResultSize);

    RequestManager.send(&Status, sizeof(int32_t), MPI_BYTE);
    if (ResultSize)
      RequestManager.send(ResultBuf, ResultSize, MPI_BYTE);

    co_return (co_await RequestManager);
  }

  EventTy loadBinary(MPIRequestManagerTy RequestManager) {
    // Receive the target table sizes.
    size_t ImageSize = 0;
    size_t EntryCount = 0;
    RequestManager.receive(&ImageSize, 1, MPI_UINT64_T);
    RequestManager.receive(&EntryCount, 1, MPI_UINT64_T);

    if (auto Error = co_await RequestManager; Error)
      co_return Error;

    llvm::SmallVector<size_t> EntryNameSizes(EntryCount);

    RequestManager.receive(EntryNameSizes.begin(), EntryCount, MPI_UINT64_T);

    if (auto Error = co_await RequestManager; Error)
      co_return Error;

    // Create the device name with the appropriate sizes and receive its
    // content.
    DeviceImage *Image =
        RemoteImages
            .emplace_back(std::make_unique<DeviceImage>(ImageSize, EntryCount))
            .get();

    Image->setImageEntries(EntryNameSizes);

    // Received the image bytes and the table entries.
    RequestManager.receive(Image->ImageStart, ImageSize, MPI_BYTE);

    for (size_t I = 0; I < EntryCount; I++) {
      RequestManager.receive(&Image->Entries[I].Reserved, 1, MPI_UINT64_T);
      RequestManager.receive(&Image->Entries[I].Version, 1, MPI_UINT16_T);
      RequestManager.receive(&Image->Entries[I].Kind, 1, MPI_UINT16_T);
      RequestManager.receive(&Image->Entries[I].Flags, 1, MPI_INT32_T);
      RequestManager.receive(&Image->Entries[I].Address, 1, MPI_UINT64_T);
      RequestManager.receive(Image->Entries[I].SymbolName, EntryNameSizes[I],
                             MPI_CHAR);
      RequestManager.receive(&Image->Entries[I].Size, 1, MPI_UINT64_T);
      RequestManager.receive(&Image->Entries[I].Data, 1, MPI_INT32_T);
      RequestManager.receive(&Image->Entries[I].AuxAddr, 1, MPI_UINT64_T);
    }

    if (auto Error = co_await RequestManager; Error)
      co_return Error;

    int32_t PluginId, DeviceId;

    std::tie(PluginId, DeviceId) =
        EventSystem.mapDeviceId(RequestManager.DeviceId);

    __tgt_device_binary Binary;

    PluginManager.Plugins[PluginId]->load_binary(DeviceId, Image, &Binary);

    RequestManager.send(&Binary.handle, sizeof(void *), MPI_BYTE);

    co_return (co_await RequestManager);
  }

  EventTy getGlobal(MPIRequestManagerTy RequestManager) {
    __tgt_device_binary Binary;
    uint64_t Size = 0;
    llvm::SmallVector<char> Name;
    void *DevicePtr = nullptr;
    uint32_t NameSize = 0;

    RequestManager.receive(&Binary.handle, sizeof(void *), MPI_BYTE);
    RequestManager.receive(&Size, 1, MPI_UINT64_T);
    RequestManager.receive(&NameSize, 1, MPI_UINT32_T);

    if (auto Error = co_await RequestManager; Error)
      co_return Error;

    Name.resize(NameSize);
    RequestManager.receive(Name.data(), NameSize, MPI_CHAR);

    if (auto Error = co_await RequestManager; Error)
      co_return Error;

    int32_t PluginId, DeviceId;

    std::tie(PluginId, DeviceId) =
        EventSystem.mapDeviceId(RequestManager.DeviceId);

    PluginManager.Plugins[PluginId]->get_global(Binary, Size, Name.data(),
                                                &DevicePtr);

    RequestManager.send(&DevicePtr, sizeof(void *), MPI_BYTE);
    RequestManager.send(nullptr, 0, MPI_BYTE);
    co_return (co_await RequestManager);
  }

  EventTy getFunction(MPIRequestManagerTy RequestManager) {
    __tgt_device_binary Binary;
    uint32_t Size = 0;
    llvm::SmallVector<char> Name;
    void *KernelPtr = nullptr;

    RequestManager.receive(&Binary.handle, sizeof(void *), MPI_BYTE);
    RequestManager.receive(&Size, 1, MPI_UINT32_T);

    if (auto Error = co_await RequestManager; Error)
      co_return Error;

    Name.resize(Size);
    RequestManager.receive(Name.data(), Size, MPI_CHAR);

    if (auto Error = co_await RequestManager; Error)
      co_return Error;

    int32_t PluginId, DeviceId;

    std::tie(PluginId, DeviceId) =
        EventSystem.mapDeviceId(RequestManager.DeviceId);

    PluginManager.Plugins[PluginId]->get_function(Binary, Name.data(),
                                                  &KernelPtr);

    RequestManager.send(&KernelPtr, sizeof(void *), MPI_BYTE);
    RequestManager.send(nullptr, 0, MPI_BYTE);
    co_return (co_await RequestManager);
  }

  EventTy getDeviceType(MPIRequestManagerTy RequestManager) {
    DeviceType QueryResult = DeviceType::UNKNOWN_DEVICE;

    int32_t PluginId, DeviceId;

    std::tie(PluginId, DeviceId) =
        EventSystem.mapDeviceId(RequestManager.DeviceId);

    QueryResult = PluginManager.Plugins[PluginId]->getDeviceType(DeviceId);

    RequestManager.send(&QueryResult, sizeof(int), MPI_BYTE);

    co_return (co_await RequestManager);
  }

  EventTy synchronize(MPIRequestManagerTy RequestManager) {
    void *HstAsyncInfoPtr = nullptr;
    bool DeviceOpStatus = true;

    RequestManager.receive(&HstAsyncInfoPtr, sizeof(void *), MPI_BYTE);

    if (auto Error = co_await RequestManager; Error)
      co_return Error;

    int32_t PluginId, DeviceId;

    std::tie(PluginId, DeviceId) =
        EventSystem.mapDeviceId(RequestManager.DeviceId);

    if (auto Error =
            co_await waitAsyncOpEnd(PluginId, DeviceId, HstAsyncInfoPtr);
        Error)
      REPORT("Synchronize event failed with msg: %s\n",
             toString(std::move(Error)).data());

    double KernelTime = finishKernelTiming(HstAsyncInfoPtr, PluginId, DeviceId);

    /*printf(
        "REAL ASYNC KERNEL TIME path=synchronize async=%p time=%.9f\n",
        HstAsyncInfoPtr,
        KernelTime);
    fflush(stdout);*/

    /*RequestManager.send(
        &KernelTime,
        1,
        MPI_DOUBLE);*/

    // Event completion notification
    /*RequestManager.send(nullptr, 0, MPI_BYTE);

    co_return (co_await RequestManager);*/

    // synchronize
    RequestManager.send(&DeviceOpStatus, sizeof(bool), MPI_BYTE);

    if (!DeviceOpStatus)
      co_return (co_await RequestManager);

    RequestManager.send(nullptr, 0, MPI_BYTE);

    co_return (co_await RequestManager);
  }

  EventTy initAsyncInfo(MPIRequestManagerTy RequestManager) {
    __tgt_async_info *TgtAsyncInfoPtr = nullptr;

    int32_t PluginId, DeviceId;

    std::tie(PluginId, DeviceId) =
        EventSystem.mapDeviceId(RequestManager.DeviceId);

    PluginManager.Plugins[PluginId]->init_async_info(DeviceId,
                                                     &TgtAsyncInfoPtr);

    RequestManager.send(&TgtAsyncInfoPtr, sizeof(void *), MPI_BYTE);

    co_return (co_await RequestManager);
  }

  EventTy initDeviceInfo(MPIRequestManagerTy RequestManager) {
    __tgt_device_info DeviceInfo;
    const char *ErrStr = nullptr;

    RequestManager.receive(&DeviceInfo, sizeof(__tgt_device_info), MPI_BYTE);

    if (auto Error = co_await RequestManager; Error)
      co_return Error;

    int32_t PluginId, DeviceId;

    std::tie(PluginId, DeviceId) =
        EventSystem.mapDeviceId(RequestManager.DeviceId);

    PluginManager.Plugins[PluginId]->init_device_info(DeviceId, &DeviceInfo,
                                                      &ErrStr);

    RequestManager.send(&DeviceInfo, sizeof(__tgt_device_info), MPI_BYTE);

    co_return (co_await RequestManager);
  }

  double finishKernelTiming(void *HstAsyncInfoPtr, int32_t PluginId,
                            int32_t DeviceId) {
    auto *AsyncHandle = MapAsyncInfo(HstAsyncInfoPtr, PluginId, DeviceId);

    std::lock_guard<std::mutex> Lock(AsyncHandle->AsyncInfoMutex);

    if (AsyncHandle->KernelLaunchTimes.empty())
      return 0.0;

    auto KernelStart = AsyncHandle->KernelLaunchTimes.front();

    AsyncHandle->KernelLaunchTimes.pop_front();

    auto KernelEnd = std::chrono::steady_clock::now();

    return std::chrono::duration<double>(KernelEnd - KernelStart).count();
  }

  EventTy queryAsync(MPIRequestManagerTy RequestManager) {
    void *HstAsyncInfoPtr = nullptr;

    RequestManager.receive(&HstAsyncInfoPtr, sizeof(void *), MPI_BYTE);

    if (auto Error = co_await RequestManager; Error)
      co_return Error;

    int32_t PluginId, DeviceId;

    std::tie(PluginId, DeviceId) =
        EventSystem.mapDeviceId(RequestManager.DeviceId);

    if (auto Error =
            co_await waitAsyncOpEnd(PluginId, DeviceId, HstAsyncInfoPtr);
        Error)
      REPORT("QueryAsync event failed with msg: %s\n",
             toString(std::move(Error)).data());

    double KernelTime = 0.0;

    auto *AsyncHandle = MapAsyncInfo(HstAsyncInfoPtr, PluginId, DeviceId);

    {
      std::lock_guard<std::mutex> Lock(AsyncHandle->AsyncInfoMutex);

      auto *TgtAsyncInfo = AsyncHandle->AsyncInfoPtr.get();

      // query_async() inside waitAsyncOpEnd() has completed the
      // backend operation. CUDA collectKernelTiming() therefore
      // has populated KernelExecutionTime with the device-side
      // elapsed kernel time.
      KernelTime = TgtAsyncInfo->KernelExecutionTime;

      // Consume the measurement exactly once.
      TgtAsyncInfo->KernelExecutionTime = 0.0;

      // Keep the fallback launch timestamps in sync.
      if (!AsyncHandle->KernelLaunchTimes.empty())
        AsyncHandle->KernelLaunchTimes.pop_front();
    }

    RequestManager.send(&KernelTime, 1, MPI_DOUBLE);

    // Event completion notification
    RequestManager.send(nullptr, 0, MPI_BYTE);

    co_return (co_await RequestManager);
  }

  EventTy printDeviceInfo(MPIRequestManagerTy RequestManager) {
    int32_t PluginId, DeviceId;

    std::tie(PluginId, DeviceId) =
        EventSystem.mapDeviceId(RequestManager.DeviceId);

    PluginManager.Plugins[PluginId]->print_device_info(DeviceId);

    RequestManager.send(nullptr, 0, MPI_BYTE);
    co_return (co_await RequestManager);
  }

  EventTy dataLock(MPIRequestManagerTy RequestManager) {
    void *Ptr = nullptr;
    int64_t Size = 0;
    void *LockedPtr = nullptr;

    RequestManager.receive(&Ptr, sizeof(void *), MPI_BYTE);
    RequestManager.receive(&Size, 1, MPI_INT64_T);

    if (auto Err = co_await RequestManager; Err)
      co_return Err;

    int32_t PluginId, DeviceId;

    std::tie(PluginId, DeviceId) =
        EventSystem.mapDeviceId(RequestManager.DeviceId);

    PluginManager.Plugins[PluginId]->data_lock(DeviceId, Ptr, Size, &LockedPtr);

    RequestManager.send(&LockedPtr, sizeof(void *), MPI_BYTE);
    co_return (co_await RequestManager);
  }

  EventTy dataUnlock(MPIRequestManagerTy RequestManager) {
    void *Ptr = nullptr;
    RequestManager.receive(&Ptr, sizeof(void *), MPI_BYTE);

    if (auto Err = co_await RequestManager; Err)
      co_return Err;

    int32_t PluginId, DeviceId;

    std::tie(PluginId, DeviceId) =
        EventSystem.mapDeviceId(RequestManager.DeviceId);

    PluginManager.Plugins[PluginId]->data_unlock(DeviceId, Ptr);

    RequestManager.send(nullptr, 0, MPI_BYTE);
    co_return (co_await RequestManager);
  }

  EventTy dataNotifyMapped(MPIRequestManagerTy RequestManager) {
    void *HstPtr = nullptr;
    int64_t Size = 0;
    RequestManager.receive(&HstPtr, sizeof(void *), MPI_BYTE);
    RequestManager.receive(&Size, 1, MPI_INT64_T);

    if (auto Err = co_await RequestManager; Err)
      co_return Err;

    int32_t PluginId, DeviceId;

    std::tie(PluginId, DeviceId) =
        EventSystem.mapDeviceId(RequestManager.DeviceId);

    PluginManager.Plugins[PluginId]->data_notify_mapped(DeviceId, HstPtr, Size);

    RequestManager.send(nullptr, 0, MPI_BYTE);
    co_return (co_await RequestManager);
  }

  EventTy dataNotifyUnmapped(MPIRequestManagerTy RequestManager) {
    void *HstPtr = nullptr;
    RequestManager.receive(&HstPtr, sizeof(void *), MPI_BYTE);

    if (auto Err = co_await RequestManager; Err)
      co_return Err;

    int32_t PluginId, DeviceId;

    std::tie(PluginId, DeviceId) =
        EventSystem.mapDeviceId(RequestManager.DeviceId);

    PluginManager.Plugins[PluginId]->data_notify_unmapped(DeviceId, HstPtr);

    RequestManager.send(nullptr, 0, MPI_BYTE);
    co_return (co_await RequestManager);
  }

  EventTy exit(MPIRequestManagerTy RequestManager,
               std::atomic<EventSystemStateTy> &EventSystemState) {
    EventSystemStateTy OldState =
        EventSystemState.exchange(EventSystemStateTy::EXITED);
    assert(OldState != EventSystemStateTy::EXITED &&
           "Exit event received multiple times");

    // Event completion notification
    RequestManager.send(nullptr, 0, MPI_BYTE);

    co_return (co_await RequestManager);
  }

  /// Function executed by the event handler threads.
  void runEventHandler(std::stop_token Stop, EventQueue &Queue) {
    while (EventSystem.EventSystemState == EventSystemStateTy::RUNNING ||
           Queue.size() > 0) {
      EventTy Event = Queue.pop(Stop);

      // Re-checks the stop condition when no event was found.
      if (Event.empty()) {
        continue;
      }

      const bool Stats = proxyEventStatsEnabled();
      if (Stats) {
        auto &Promise = Event.getHandle().promise();
        if (Promise.StatFirstResumeUs == 0)
          Promise.StatFirstResumeUs = proxyNowUs();
        ++Promise.StatResumes;
      }

      {
        // One rotation on this thread: thread-local, so push/pop. The gap
        // between the event's lifetime range starting and its first resume
        // range is its queue wait.
        ompfile::trace::Scope Trace(
            ompfile::trace::Domain::MPP,
            ompfile::trace::Enabled ? eventTypeName(Event.getEventType())
                                    : "resume",
            ompfile::trace::Color::Other);

        Event.resume();

        // Bounded in-place retry (OMPTARGET_MPI_PROXY_EVENT_SPIN), so an event
        // waiting on its counterpart does not pay a queue rotation per poll.
        for (unsigned Spin = proxyEventSpin(); Spin > 0 && !Event.done();
             --Spin)
          Event.resume();
      }

      if (!Event.done()) {
        Queue.push(std::move(Event));
        continue;
      }

      {
        auto &Promise = Event.getHandle().promise();
        ompfile::trace::rangeEnd(ompfile::trace::Domain::MPP,
                                 Promise.TraceRangeId);
        Promise.TraceRangeId = 0;
      }

      if (Stats) {
        auto &Promise = Event.getHandle().promise();
        if (Promise.StatCreatedUs != 0) {
          const uint64_t Now = proxyNowUs();
          const uint64_t First = Promise.StatFirstResumeUs
                                     ? Promise.StatFirstResumeUs
                                     : Promise.StatCreatedUs;
          proxyEventStats().add(Event.getEventType(),
                                First - Promise.StatCreatedUs, Now - First,
                                Promise.StatResumes);
        }
      }

      auto Error = Event.getError();
      if (Error)
        REPORT("Internal event failed with msg: %s\n",
               toString(std::move(Error)).data());
    }
  }

  /// Gate thread procedure.
  ///
  /// Caller thread will spawn the event handlers, execute the gate logic and
  /// wait until the event system receive an Exit event.
  void runGateThread() {
    // Device image to be used by this gate thread.
    // DeviceImage Image;

    // Updates the event state and
    EventSystem.EventSystemState = EventSystemStateTy::RUNNING;
    ompfile::trace::nameThisThread("mpp-gate");

    // Spawns the event handlers: exec, then data, then io, positionally. Each
    // pool is at least one thread, whatever the knob says, so no queue is ever
    // left without a consumer.
    const int NumExec = std::max(1, NumExecEventHandlers.get());
    const int NumData = std::max(1, NumDataEventHandlers.get());
    const int NumIo = std::max(1, NumIoEventHandlers.get());
    llvm::SmallVector<std::jthread> EventHandlers;
    EventHandlers.resize(NumExec + NumData + NumIo);
    for (int Idx = 0; Idx < NumExec + NumData + NumIo; Idx++) {
      EventQueue *Queue = &EventSystem.IoEventQueue;
      std::string Name = "mpp-io-" + std::to_string(Idx - NumExec - NumData);
      if (Idx < NumExec) {
        Queue = &EventSystem.ExecEventQueue;
        Name = "mpp-exec-" + std::to_string(Idx);
      } else if (Idx < NumExec + NumData) {
        Queue = &EventSystem.DataEventQueue;
        Name = "mpp-data-" + std::to_string(Idx - NumExec);
      }
      EventHandlers[Idx] = std::jthread(
          [this, Queue, Name = std::move(Name)](std::stop_token Stop) {
            ompfile::trace::nameThisThread(Name.c_str());
            runEventHandler(Stop, *Queue);
          });
    }

    // Executes the gate thread logic
    while (EventSystem.EventSystemState == EventSystemStateTy::RUNNING) {
      // Checks for new incoming event requests.
      MPI_Message EventReqMsg;
      MPI_Status EventStatus;
      int HasReceived = false;
      ompfileWithMPICallLock([&]() {
        return MPI_Improbe(MPI_ANY_SOURCE,
                           static_cast<int>(ControlTagsTy::EVENT_REQUEST),
                           EventSystem.GateThreadComm, &HasReceived,
                           &EventReqMsg, MPI_STATUS_IGNORE);
      });

      // If none was received, wait for `EVENT_POLLING_RATE`us for the next
      // check.
      if (!HasReceived) {
        std::this_thread::sleep_for(
            std::chrono::microseconds(EventPollingRate.get()));
        continue;
      }

      // Acquires the event information from the received request, which are:
      // - Event type
      // - Event tag
      // - Target comm
      // - Event source rank
      int EventInfo[3];
      ompfileWithMPICallLock([&]() {
        return MPI_Mrecv(EventInfo, 3, MPI_INT, &EventReqMsg, &EventStatus);
      });
      const auto NewEventType = static_cast<EventTypeTy>(EventInfo[0]);
      // Origin = the creator of the event = the notification's source rank;
      // must match the (EventId, OriginRank) mapping the origin side used.
      MPIRequestManagerTy RequestManager(
          EventSystem.getNewEventComm(EventInfo[1], EventStatus.MPI_SOURCE),
          EventSystem.getEventMPITag(EventInfo[1], EventStatus.MPI_SOURCE),
          EventStatus.MPI_SOURCE, EventInfo[2]);

      // Creates a new receive event of 'event_type' type.
      using enum EventTypeTy;
      EventTy NewEvent;
      switch (NewEventType) {
      case RETRIEVE_NUM_DEVICES:
        NewEvent = retrieveNumDevices(std::move(RequestManager));
        break;
      case IS_PLUGIN_COMPATIBLE:
        NewEvent = isPluginCompatible(std::move(RequestManager));
        break;
      case IS_DEVICE_COMPATIBLE:
        NewEvent = isDeviceCompatible(std::move(RequestManager));
        break;
      case INIT_DEVICE:
        NewEvent = initDevice(std::move(RequestManager));
        break;
      case INIT_RECORD_REPLAY:
        NewEvent = initRecordReplay(std::move(RequestManager));
        break;
      case IS_DATA_EXCHANGABLE:
        NewEvent = isDataExchangable(std::move(RequestManager));
        break;
      case ALLOC:
        NewEvent = allocateBuffer(std::move(RequestManager));
        break;
      case DELETE:
        NewEvent = deleteBuffer(std::move(RequestManager));
        break;
      case SUBMIT:
        NewEvent = submit(std::move(RequestManager));
        break;
      case RETRIEVE:
        NewEvent = retrieve(std::move(RequestManager));
        break;
      case LOCAL_EXCHANGE:
        NewEvent = exchange(std::move(RequestManager));
        break;
      case EXCHANGE_SRC:
        NewEvent = exchangeSrc(std::move(RequestManager));
        break;
      case EXCHANGE_DST:
        NewEvent = exchangeDst(std::move(RequestManager));
        break;
      case EXIT:
        NewEvent =
            exit(std::move(RequestManager), EventSystem.EventSystemState);
        break;
      case LOAD_BINARY:
        NewEvent = loadBinary(std::move(RequestManager));
        break;
      case GET_GLOBAL:
        NewEvent = getGlobal(std::move(RequestManager));
        break;
      case GET_FUNCTION:
        NewEvent = getFunction(std::move(RequestManager));
        break;
      case GET_DEVICE_TYPE:
        NewEvent = getDeviceType(std::move(RequestManager));
        break;
      case LAUNCH_KERNEL:
        NewEvent = launchKernel(std::move(RequestManager));
        break;
      case DEVICE_LIB_CALL:
        NewEvent = deviceLibCall(std::move(RequestManager));
        break;
      case SYNCHRONIZE:
        NewEvent = synchronize(std::move(RequestManager));
        break;
      case OMPFILE_PING:
      case OMPFILE_OPEN:
      case OMPFILE_CLOSE:
      case OMPFILE_PREAD:
      case OMPFILE_PREAD_NO_STAGE:
      case OMPFILE_DIRTY_OWNER_PREAD:
      case OMPFILE_DIRTY_OWNER_PREAD_BATCH:
      case OMPFILE_DIRTY_OWNER_QUERY:
      case OMPFILE_PWRITE:
      case OMPFILE_FRESHNESS_QUERY:
      case OMPFILE_FRESHNESS_WRITE_COMMIT:
      case OMPFILE_FLUSH_DIRTY_TILE:
      case OMPFILE_SCHED_REQUEST:
      case OMPFILE_SCHED_REQUEST_BATCH:
      case OMPFILE_IO_TASK:
        // File-I/O events (isFileIoEvent): the libompfile server
        // (ProxyOmpFile.h).
        NewEvent =
            OmpFile.createFileIoEvent(NewEventType, std::move(RequestManager));
        break;
      case INIT_ASYNC_INFO:
        NewEvent = initAsyncInfo(std::move(RequestManager));
        break;
      case INIT_DEVICE_INFO:
        NewEvent = initDeviceInfo(std::move(RequestManager));
        break;
      case QUERY_ASYNC:
        NewEvent = queryAsync(std::move(RequestManager));
        break;
      case PRINT_DEVICE_INFO:
        NewEvent = printDeviceInfo(std::move(RequestManager));
        break;
      case DATA_LOCK:
        NewEvent = dataLock(std::move(RequestManager));
        break;
      case DATA_UNLOCK:
        NewEvent = dataUnlock(std::move(RequestManager));
        break;
      case DATA_NOTIFY_MAPPED:
        NewEvent = dataNotifyMapped(std::move(RequestManager));
        break;
      case DATA_NOTIFY_UNMAPPED:
        NewEvent = dataNotifyUnmapped(std::move(RequestManager));
        break;
      case SYNC:
        assert(false && "Trying to create a local event on a remote node");
      }

      // Label the event with the type it was created from. The coroutine
      // promise defaults every event to SYNC (that default is meant for the
      // origin's locally created sync events), and the gate thread never
      // overrode it, so on the proxy getEventType() always answered SYNC.
      // Nothing depended on it before the per-type timing below.
      if (!NewEvent.empty())
        NewEvent.setEventType(NewEventType);

      if (proxyEventStatsEnabled() && !NewEvent.empty())
        NewEvent.getHandle().promise().StatCreatedUs = proxyNowUs();

      // Route on the local NewEventType (the label written above is the same
      // value, but this is the unambiguous source). Queue policy is documented
      // on EventSystemTy's queue members.
      const bool IsExec =
          NewEventType == LAUNCH_KERNEL || NewEventType == DEVICE_LIB_CALL;
      const bool IsIo = isFileIoEvent(NewEventType);

      // Event lifetime range: starts here, ends in whichever handler thread
      // completes it. The payload is the correlation key the origin side also
      // knows, (logical event id << 32) | origin rank, so origin and proxy
      // reports can be lined up event by event.
      if (!NewEvent.empty()) {
        const uint64_t Key =
            (static_cast<uint64_t>(static_cast<uint32_t>(EventInfo[1])) << 32) |
            static_cast<uint32_t>(EventStatus.MPI_SOURCE);
        NewEvent.getHandle().promise().TraceRangeId = ompfile::trace::rangeStart(
            ompfile::trace::Domain::MPP, eventTypeName(NewEventType),
            IsExec ? ompfile::trace::Color::Exec
            : IsIo ? ompfile::trace::Color::Io
                   : ompfile::trace::Color::Data,
            Key);
      }

      if (IsExec) {
        EventSystem.ExecEventQueue.push(std::move(NewEvent));
      } else if (IsIo) {
        EventSystem.IoEventQueue.push(std::move(NewEvent));
      } else {
        EventSystem.DataEventQueue.push(std::move(NewEvent));
      }
    }

    assert(EventSystem.EventSystemState == EventSystemStateTy::EXITED &&
           "Event State should be EXITED after receiving an Exit event");
  }

  /// The plugins of this proxy, for the ompx_local_device_* exports.
  RemotePluginManager &plugins() { return PluginManager; }

private:
  llvm::SmallVector<std::unique_ptr<AsyncInfoHandle>> AsyncInfoList;
  llvm::SmallVector<std::unique_ptr<DeviceImage>> RemoteImages;
  using AsyncInfoKeyTy = std::tuple<void *, int32_t, int32_t>;
  std::map<AsyncInfoKeyTy, AsyncInfoHandle *> AsyncInfoTable;
  RemotePluginManager PluginManager;
  EventSystemTy EventSystem;
  /// Number of execute event handlers to spawn.
  IntEnvar NumExecEventHandlers;
  /// Number of data event handlers to spawn.
  IntEnvar NumDataEventHandlers;
  /// Number of file-I/O event handlers to spawn (EventSystemTy::IoEventQueue).
  IntEnvar NumIoEventHandlers;
  /// Polling rate period (us) used by event handlers.
  IntEnvar EventPollingRate;
  /// The libompfile server: file events, staging, owner forwarding
  /// (ProxyOmpFile.h).
  ProxyOmpFile OmpFile;
  // Mutex for AsyncInfoTable
  std::mutex TableMutex;
};

//===----------------------------------------------------------------------===//
// Local device API for target regions running on this proxy.
//
// A target region placed on a proxy's host device runs in this process. The
// functions below let its body use the proxy's own GPUs (the non-host remote
// plugins) through the same plugin layer the origin reaches with
// ompx_device_blas_*: device memory, copies and the deviceLibCall BLAS path.
// The body finds them with dlsym(RTLD_DEFAULT, ...) (the proxy links with
// --export-dynamic), so an app needs no vendor library and no vendor build:
// the vendor BLAS is the plugin's dlopened one. Device numbers are local:
// 0 .. ompx_local_device_count()-1 over this proxy's GPUs, in plugin order.
// Every call is synchronous; a failure returns non-zero (or nullptr).
//===----------------------------------------------------------------------===//

namespace {
struct LocalDeviceTableTy {
  std::once_flag Once;
  llvm::SmallVector<std::pair<int32_t, int32_t>> Devices; // PluginId, DeviceId
  std::mutex InitMutex;
  llvm::SmallVector<bool> Initialized;
};
/// Never destroyed: the exports may run until the process exits, and the
/// proxy builds with -Wglobal-constructors.
LocalDeviceTableTy &localDeviceTable() {
  static LocalDeviceTableTy *Table = new LocalDeviceTableTy();
  return *Table;
}

void buildLocalDeviceTable() {
  std::call_once(localDeviceTable().Once, [] {
    if (!LocalDeviceProxy)
      return;
    auto &PM = LocalDeviceProxy->plugins();
    for (int32_t PluginId = 0; PluginId < PM.getNumUsedPlugins(); ++PluginId) {
      auto Arch = PM.Plugins[PluginId]->getTripleArch();
      if (Arch != llvm::Triple::nvptx64 && Arch != llvm::Triple::amdgcn)
        continue;
      for (int32_t DeviceId = 0; DeviceId < PM.getNumDevices(PluginId);
           ++DeviceId)
        localDeviceTable().Devices.emplace_back(PluginId, DeviceId);
    }
    localDeviceTable().Initialized.assign(localDeviceTable().Devices.size(),
                                        false);
  });
}

/// Resolve local device \p Dev, initializing it on first use.
GenericPluginTy *localDevice(int Dev, int32_t &DeviceId) {
  buildLocalDeviceTable();
  if (Dev < 0 || Dev >= int(localDeviceTable().Devices.size()))
    return nullptr;
  auto [PluginId, Id] = localDeviceTable().Devices[Dev];
  GenericPluginTy *Plugin =
      LocalDeviceProxy->plugins().Plugins[PluginId].get();
  {
    std::lock_guard<std::mutex> Lock(localDeviceTable().InitMutex);
    if (!localDeviceTable().Initialized[Dev]) {
      if (!Plugin->is_device_initialized(Id) &&
          Plugin->init_device(Id) != OFFLOAD_SUCCESS)
        return nullptr;
      localDeviceTable().Initialized[Dev] = true;
    }
  }
  DeviceId = Id;
  return Plugin;
}

int localBlasCall(int Dev, DeviceBlasCallTy Call, void *Payload,
                  uint64_t PayloadSize, void *Result, uint64_t ResultSize) {
  int32_t DeviceId;
  GenericPluginTy *Plugin = localDevice(Dev, DeviceId);
  if (!Plugin)
    return 1;
  return Plugin->device_lib_call(DeviceId, DeviceLibIdTy::BLAS, uint32_t(Call),
                                 Payload, PayloadSize, Result, ResultSize,
                                 /*AsyncInfoPtr=*/nullptr) == OFFLOAD_SUCCESS
             ? 0
             : 1;
}
} // namespace

extern "C" {

int ompx_local_device_count(void) {
  buildLocalDeviceTable();
  return int(localDeviceTable().Devices.size());
}

void *ompx_local_device_alloc(size_t Bytes, int Dev) {
  int32_t DeviceId;
  GenericPluginTy *Plugin = localDevice(Dev, DeviceId);
  if (!Plugin || !Bytes)
    return nullptr;
  return Plugin->data_alloc(DeviceId, int64_t(Bytes), /*HostPtr=*/nullptr,
                            TARGET_ALLOC_DEFAULT);
}

int ompx_local_device_free(void *Ptr, int Dev) {
  int32_t DeviceId;
  GenericPluginTy *Plugin = localDevice(Dev, DeviceId);
  if (!Plugin)
    return 1;
  if (!Ptr)
    return 0;
  return Plugin->data_delete(DeviceId, Ptr, TARGET_ALLOC_DEFAULT) ==
                 OFFLOAD_SUCCESS
             ? 0
             : 1;
}

/// Copy \p Bytes to device memory (\p ToDevice != 0) or back to the host.
int ompx_local_device_memcpy(void *Dst, const void *Src, size_t Bytes,
                             int ToDevice, int Dev) {
  int32_t DeviceId;
  GenericPluginTy *Plugin = localDevice(Dev, DeviceId);
  if (!Plugin)
    return 1;
  if (!Bytes)
    return 0;
  int32_t Rc =
      ToDevice ? Plugin->data_submit(DeviceId, Dst, const_cast<void *>(Src),
                                     int64_t(Bytes))
               : Plugin->data_retrieve(DeviceId, Dst, const_cast<void *>(Src),
                                       int64_t(Bytes));
  return Rc == OFFLOAD_SUCCESS ? 0 : 1;
}

// Same signatures and semantics as ompx_device_blas_* (ompx_device_blas.h),
// over local device numbers.

int ompx_local_device_blas_spotrf(int Dev, int Uplo, int N, float *A, int Lda,
                                  int *Info) {
  DeviceBlasSpotrfPayloadTy P{};
  P.A = A;
  P.Uplo = Uplo;
  P.N = N;
  P.Lda = Lda;
  int64_t Result = 0;
  int Rc = localBlasCall(Dev, DeviceBlasCallTy::SPOTRF, &P, sizeof(P), &Result,
                         sizeof(Result));
  if (Info)
    *Info = int(Result);
  return Rc;
}

int ompx_local_device_blas_strsm(int Dev, int Side, int Uplo, int Trans,
                                 int Diag, int M, int N, float Alpha,
                                 const float *A, int Lda, float *B, int Ldb) {
  DeviceBlasStrsmPayloadTy P{};
  P.A = const_cast<float *>(A);
  P.B = B;
  P.Side = Side;
  P.Uplo = Uplo;
  P.Trans = Trans;
  P.Diag = Diag;
  P.M = M;
  P.N = N;
  P.Lda = Lda;
  P.Ldb = Ldb;
  P.Alpha = Alpha;
  return localBlasCall(Dev, DeviceBlasCallTy::STRSM, &P, sizeof(P), nullptr,
                       0);
}

int ompx_local_device_blas_ssyrk(int Dev, int Uplo, int Trans, int N, int K,
                                 float Alpha, const float *A, int Lda,
                                 float Beta, float *C, int Ldc) {
  DeviceBlasSsyrkPayloadTy P{};
  P.A = const_cast<float *>(A);
  P.C = C;
  P.Uplo = Uplo;
  P.Trans = Trans;
  P.N = N;
  P.K = K;
  P.Lda = Lda;
  P.Ldc = Ldc;
  P.Alpha = Alpha;
  P.Beta = Beta;
  return localBlasCall(Dev, DeviceBlasCallTy::SSYRK, &P, sizeof(P), nullptr,
                       0);
}

int ompx_local_device_blas_sgemm(int Dev, int TransA, int TransB, int M, int N,
                                 int K, float Alpha, const float *A, int Lda,
                                 const float *B, int Ldb, float Beta, float *C,
                                 int Ldc) {
  DeviceBlasSgemmPayloadTy P{};
  P.A = const_cast<float *>(A);
  P.B = const_cast<float *>(B);
  P.C = C;
  P.TransA = TransA;
  P.TransB = TransB;
  P.M = M;
  P.N = N;
  P.K = K;
  P.Lda = Lda;
  P.Ldb = Ldb;
  P.Ldc = Ldc;
  P.Alpha = Alpha;
  P.Beta = Beta;
  return localBlasCall(Dev, DeviceBlasCallTy::SGEMM, &P, sizeof(P), nullptr,
                       0);
}

} // extern "C"

int main(int argc, char **argv) {
  ProxyDevice PD;
  PD.runGateThread();
  return 0;
}
