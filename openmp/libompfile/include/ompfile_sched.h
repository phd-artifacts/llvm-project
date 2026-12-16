#ifndef OMPFILE_SCHED_H
#define OMPFILE_SCHED_H

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

namespace ompfile {

constexpr uint32_t OMPFILE_SCHED_BATCH_ABI_VERSION = 1u;
constexpr uint32_t OMPFILE_IO_HINT_ABI_VERSION = 1u;
constexpr uint32_t OMPFILE_FRESHNESS_QUERY_ABI_VERSION = 1u;

enum class OmpFileFreshnessDecision : uint32_t {
  USE_LOCAL = 0,
  READ_PFS = 1,
  WAIT_OR_FAIL = 2,
  COPY_FROM_RANK = 3,
};

// The write_through_mode argument of ompfile_mpp_freshness_write_commit. The
// first two are the stage's. The other two bracket a write-behind write: BEGIN
// makes the new version current before its bytes are on the source, so readers
// without that version's copy wait (the query answers COPY_FROM_RANK), and END,
// which adds no version, lets them read the source once no write of the key is
// in flight. One rank at a time may have writes in flight on a key: BEGIN from
// another fails with EBUSY, which keeps ordered writes ordered on the source.
enum OmpFileFreshnessCommitMode : int {
  OMPFILE_COMMIT_WRITE_BACK = 0,
  OMPFILE_COMMIT_WRITE_THROUGH = 1,
  OMPFILE_COMMIT_IN_FLIGHT_BEGIN = 2,
  OMPFILE_COMMIT_IN_FLIGHT_END = 3,
};

enum OmpFileIOHintFlags : uint32_t {
  OMPFILE_IO_HINT_HAS_EPOCH = 1u << 0,
  OMPFILE_IO_HINT_HAS_STREAM = 1u << 1,
  OMPFILE_IO_HINT_HAS_TILE = 1u << 2,
  OMPFILE_IO_HINT_HAS_ROLE = 1u << 3,
};

enum OmpFileIOHintRole : uint32_t {
  OMPFILE_IO_ROLE_UNKNOWN = 0,
  OMPFILE_IO_ROLE_SOURCE_READ = 1,
  OMPFILE_IO_ROLE_TARGET_READ = 2,
  OMPFILE_IO_ROLE_WRITE = 3,
};

struct OmpFileIOHint {
  uint32_t AbiVersion = OMPFILE_IO_HINT_ABI_VERSION;
  uint32_t HintFlags = 0;
  uint64_t EpochId = 0;
  uint64_t StreamId = 0;
  uint64_t TileId = 0;
  uint32_t Role = OMPFILE_IO_ROLE_UNKNOWN;
};

enum class OmpFileIOOp : uint32_t {
  OPEN = 0,
  CLOSE = 1,
  PREAD = 2,
  PWRITE = 3,
  PREFETCH = 4,
};

// OmpFileIORequest::Flags bits.
enum OmpFileIORequestFlags : int32_t {
  // OPEN only: a placement query whose open nobody reports back with a CLOSE
  // (the proxy bridge's own pick in mppOpen). The flag keeps it out of the
  // headnode's live-handle accounting (no open handle is added for it);
  // placement is unaffected: it is placed, and counted as a plan, like any
  // OPEN.
  OMPFILE_IO_REQUEST_PLACEMENT_ONLY = 1 << 0,
  // Test hook only: OPEN's AggregatorRank is an exact requested owner.
  OMPFILE_IO_REQUEST_TEST_OPEN_OWNER = 1 << 1,
  // OPEN only: move the path's owner from AggregatorRank (its owner now) to
  // ClientRank (the proxy about to write it), sent before a handle's first
  // I/O. The headnode moves it only while the path has been opened exactly
  // once and the owner was not fixed by the test hook; the plan names the
  // owner either way, with OMPFILE_BATCH_PLAN_WRITER_BOUND when it moved. A
  // moved owner counts a live handle on ClientRank; the client releases the
  // old one with a release-only CLOSE.
  OMPFILE_IO_REQUEST_BIND_WRITER = 1 << 2,
  // With BIND_WRITER: the bind is for a first read, not a write. The headnode
  // then also requires that this is the path's first OPEN ever, so a file
  // the graph only reads is owned where its first reader ran and never
  // follows a later reader away from its warm page cache.
  OMPFILE_IO_REQUEST_BIND_FIRST_READ = 1 << 3,
};

struct OmpFileIORequest {
  uint64_t RequestId = 0;
  OmpFileIOOp Op = OmpFileIOOp::OPEN;
  int32_t FileHandle = -1;
  int32_t Flags = 0; // OmpFileIORequestFlags bits.
  int32_t Mode = 0;
  int32_t ClientRank = -1;
  // CLOSE only: the AggregatorRank of the OPEN plan whose live-handle count
  // this close releases on the headnode; -1 releases nothing. A CLOSE with
  // FileHandle < 0 only releases (the headnode plans nothing for it). Ignored
  // by every other op except TEST_OPEN_OWNER OPEN. Occupies former padding,
  // so sizeof stays 80. The test OPEN flag has no environment/public API.
  int32_t AggregatorRank = -1;
  int64_t Offset = 0;
  uint64_t Size = 0;
  uint32_t PathSize = 0;
  uint32_t HintFlags = 0;
  uint64_t EpochId = 0;
  uint64_t StreamId = 0;
  uint64_t TileId = 0;
};

struct OmpFileIOPlan {
  uint64_t RequestId = 0;
  int32_t AggregatorRank = -1;
  int32_t RemoteHandle = -1;
  int32_t Status = 0;
  int32_t Errno = 0;
  int64_t Offset = 0;
  uint64_t Size = 0;
  uint32_t PlanFlags = 0;
  uint32_t Reserved = 0;
};

enum OmpFileBatchRequestFlags : uint32_t {
  OMPFILE_BATCH_REQ_FAIL_ON_ANY_ERROR = 1u << 0,
  OMPFILE_BATCH_REQ_DISABLE_SCALAR_FALLBACK = 1u << 1,
  // The segments are no reads to plan but the file ranges a task graph's
  // plan writes (LIBOMPFILE_GRAPH_PLAN): the headnode records them, and a
  // PWRITE inside one is placed on its writer's rank. One entry per segment
  // comes back, with AggregatorRank -1.
  OMPFILE_BATCH_REQ_PLACE_WRITES = 1u << 2,
};

enum OmpFileBatchPlanFlags : uint32_t {
  OMPFILE_BATCH_PLAN_BATCH_API = 1u << 0,
  OMPFILE_BATCH_PLAN_SCALAR_FALLBACK = 1u << 1,
  OMPFILE_BATCH_PLAN_FILE_AFFINITY = 1u << 2,
  OMPFILE_BATCH_PLAN_REBALANCED = 1u << 3,
  // Scalar PWRITE plan: the range is inside a planned write range, so the
  // write goes to AggregatorRank, the writer's own rank, instead of the
  // handle's owner.
  OMPFILE_BATCH_PLAN_PLACED_WRITE = 1u << 4,
  // Scalar OPEN with OMPFILE_IO_REQUEST_BIND_WRITER: the owner moved to
  // AggregatorRank.
  OMPFILE_BATCH_PLAN_WRITER_BOUND = 1u << 5,
};

struct OmpFileIOBatchSegment {
  uint64_t SegmentId = 0;
  int32_t FileHandle = -1;
  int32_t ClientRank = -1;
  int64_t Offset = 0;
  uint64_t Size = 0;
  uint64_t PathKey = 0;
  uint32_t SegmentFlags = 0;
  uint32_t Reserved = 0;
  uint64_t EpochId = 0;
  uint64_t StreamId = 0;
  uint64_t TileId = 0;
};

struct OmpFileIOBatchRequest {
  uint32_t AbiVersion = OMPFILE_SCHED_BATCH_ABI_VERSION;
  uint32_t SegmentCount = 0;
  uint32_t RequestFlags = 0;
  uint32_t Reserved0 = 0;
  uint64_t BatchId = 0;
  uint32_t PayloadBytes = 0;
  uint32_t Reserved1 = 0;
};

struct OmpFileIOBatchPlanEntry {
  uint64_t SegmentId = 0;
  int32_t AggregatorRank = -1;
  int32_t RemoteHandle = -1;
  int32_t Status = 0;
  int32_t Errno = 0;
  int64_t Offset = 0;
  uint64_t Size = 0;
  uint32_t PlanFlags = 0;
  uint32_t Reserved = 0;
};

struct OmpFileIOBatchPlan {
  uint32_t AbiVersion = OMPFILE_SCHED_BATCH_ABI_VERSION;
  uint32_t SegmentCount = 0;
  uint32_t PlanFlags = 0;
  uint32_t Reserved0 = 0;
  uint64_t BatchId = 0;
  int32_t Status = 0;
  int32_t Errno = 0;
  uint32_t PayloadBytes = 0;
  uint32_t Reserved1 = 0;
};

struct OmpFileFreshnessQueryRequest {
  uint32_t AbiVersion = OMPFILE_FRESHNESS_QUERY_ABI_VERSION;
  uint32_t Reserved0 = 0;
  uint64_t PathKey = 0;
  uint64_t LocalVersion = 0;
  int32_t RequesterRank = -1;
  int32_t Reserved1 = 0;
};

struct OmpFileFreshnessQueryReply {
  uint32_t AbiVersion = OMPFILE_FRESHNESS_QUERY_ABI_VERSION;
  uint32_t Decision =
      static_cast<uint32_t>(OmpFileFreshnessDecision::WAIT_OR_FAIL);
  int32_t SourceRank = -1;
  int32_t Status = 0;
  int32_t Errno = 0;
  int32_t Reserved0 = 0;
  uint64_t SelectedVersion = 0;
};

static_assert(std::is_standard_layout_v<OmpFileIORequest>);
static_assert(std::is_standard_layout_v<OmpFileIOPlan>);
static_assert(std::is_standard_layout_v<OmpFileIOHint>);
static_assert(std::is_standard_layout_v<OmpFileIOBatchSegment>);
static_assert(std::is_standard_layout_v<OmpFileIOBatchRequest>);
static_assert(std::is_standard_layout_v<OmpFileIOBatchPlanEntry>);
static_assert(std::is_standard_layout_v<OmpFileIOBatchPlan>);
static_assert(std::is_standard_layout_v<OmpFileFreshnessQueryRequest>);
static_assert(std::is_standard_layout_v<OmpFileFreshnessQueryReply>);

inline uint64_t batchSegmentPayloadBytes(uint32_t segment_count) {
  return static_cast<uint64_t>(segment_count) *
         static_cast<uint64_t>(sizeof(OmpFileIOBatchSegment));
}

inline uint64_t batchPlanPayloadBytes(uint32_t segment_count) {
  return static_cast<uint64_t>(segment_count) *
         static_cast<uint64_t>(sizeof(OmpFileIOBatchPlanEntry));
}

inline bool encodeBatchSegments(const std::vector<OmpFileIOBatchSegment> &segments,
                                std::vector<uint8_t> &payload) {
  const uint64_t bytes = batchSegmentPayloadBytes(
      static_cast<uint32_t>(segments.size()));
  if (bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
    return false;
  payload.resize(static_cast<size_t>(bytes));
  if (payload.empty())
    return true;
  std::memcpy(payload.data(), segments.data(), payload.size());
  return true;
}

inline bool decodeBatchSegments(const void *payload, size_t payload_bytes,
                                uint32_t expected_segment_count,
                                std::vector<OmpFileIOBatchSegment> &segments) {
  const uint64_t expected_bytes = batchSegmentPayloadBytes(expected_segment_count);
  if (expected_bytes != static_cast<uint64_t>(payload_bytes))
    return false;
  segments.resize(expected_segment_count);
  if (expected_segment_count == 0)
    return true;
  if (!payload)
    return false;
  std::memcpy(segments.data(), payload, payload_bytes);
  return true;
}

inline bool encodeBatchPlanEntries(
    const std::vector<OmpFileIOBatchPlanEntry> &entries,
    std::vector<uint8_t> &payload) {
  const uint64_t bytes =
      batchPlanPayloadBytes(static_cast<uint32_t>(entries.size()));
  if (bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
    return false;
  payload.resize(static_cast<size_t>(bytes));
  if (payload.empty())
    return true;
  std::memcpy(payload.data(), entries.data(), payload.size());
  return true;
}

inline bool decodeBatchPlanEntries(const void *payload, size_t payload_bytes,
                                   uint32_t expected_entry_count,
                                   std::vector<OmpFileIOBatchPlanEntry> &entries) {
  const uint64_t expected_bytes = batchPlanPayloadBytes(expected_entry_count);
  if (expected_bytes != static_cast<uint64_t>(payload_bytes))
    return false;
  entries.resize(expected_entry_count);
  if (expected_entry_count == 0)
    return true;
  if (!payload)
    return false;
  std::memcpy(entries.data(), payload, payload_bytes);
  return true;
}

enum OmpFileReadContextFlags : uint32_t {
  OMPFILE_READ_CTX_HAS_PATH_KEY = 1u << 0,
  OMPFILE_READ_CTX_HAS_PLAN = 1u << 1,
};

enum OmpFileWriteContextFlags : uint32_t {
  OMPFILE_WRITE_CTX_HAS_PATH_KEY = 1u << 0,
  // PlacedRank holds the rank of a placed PWRITE plan.
  OMPFILE_WRITE_CTX_PLACED = 1u << 1,
};

struct OmpFileReadRequestContext {
  uint64_t RequestId = 0;
  int32_t FileHandle = -1;
  int32_t ClientRank = -1;
  int64_t Offset = 0;
  uint64_t Size = 0;
  uint64_t PathKey = 0;
  uint32_t ContextFlags = 0;
  uint32_t Reserved = 0;
  OmpFileIOHint Hint{};
  OmpFileIOPlan Plan{};
};

struct OmpFileWriteRequestContext {
  uint64_t RequestId = 0;
  int32_t FileHandle = -1;
  int32_t ClientRank = -1;
  int64_t Offset = 0;
  uint64_t Size = 0;
  uint64_t PathKey = 0;
  uint32_t ContextFlags = 0;
  int32_t PlacedRank = -1; // OMPFILE_WRITE_CTX_PLACED only
  OmpFileIOHint Hint{};
};

static_assert(std::is_standard_layout_v<OmpFileReadRequestContext>);
static_assert(std::is_standard_layout_v<OmpFileWriteRequestContext>);

} // namespace ompfile

#endif // OMPFILE_SCHED_H
