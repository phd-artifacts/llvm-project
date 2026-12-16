#ifndef OMPFILE_TILE_CACHE_H
#define OMPFILE_TILE_CACHE_H

// The proxy's versioned range cache (LIBOMPFILE_TILE_CACHE_MB). Pure storage:
// it holds copies of file ranges, each file's copies tagged with the one
// version they belong to, and serves a range only to a caller that names that
// version. Who assigns versions and when they are checked is
// client_context.cpp's business:
//
//  - a write commits a new version on the headnode after its bytes are on the
//    source and before the write returns;
//  - a read asks the headnode for the version before it looks here, and a miss
//    is stored under the version asked for before the source was read.
//
// So a copy that a finished write has outdated never carries the current
// version, and a range read while a write was landing is outdated by that
// write's own commit. No MPI and no libompfile state in here, so
// tests/tile_cache_test.cpp covers it directly.

#include <cstdint>
#include <cstring>
#include <iterator>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ompfile {

class TileCache {
public:
  struct Counters {
    uint64_t Hits = 0, HitBytes = 0, Misses = 0, Stale = 0;
    uint64_t Inserts = 0, Evictions = 0, Bytes = 0;
  };

  explicit TileCache(uint64_t CapacityBytes) : Capacity(CapacityBytes) {}

  bool enabled() const { return Capacity != 0; }
  bool fits(int64_t Offset, uint64_t Size) const {
    return Size != 0 && Size <= Capacity && Offset >= 0;
  }

  // Copies [Offset, Offset + Size) into Dst when one cached range of that
  // exact version covers it.
  bool lookup(uint64_t Key, uint64_t Version, int64_t Offset, void *Dst,
              uint64_t Size) {
    std::shared_ptr<Block> Found;
    {
      std::lock_guard<std::mutex> Guard(Lock);
      auto File = Files.find(Key);
      if (File != Files.end() && File->second.Version != Version) {
        ++Count.Stale;
        // Versions only grow: an older copy can never be served again.
        if (File->second.Version < Version)
          dropFile(File);
      } else if (File != Files.end()) {
        for (auto It : File->second.Ranges) {
          Block &B = **It;
          if (Offset < B.Offset || Size > B.Size ||
              static_cast<uint64_t>(Offset - B.Offset) > B.Size - Size)
            continue;
          Lru.splice(Lru.begin(), Lru, It);
          Found = *It;
          break;
        }
      }
      if (!Found) {
        ++Count.Misses;
        return false;
      }
      ++Count.Hits;
      Count.HitBytes += Size;
    }
    // Outside the lock: the block is immutable and this reference keeps it.
    std::memcpy(Dst, Found->Data.get() + (Offset - Found->Offset), Size);
    return true;
  }

  // Stores a copy. Ranges of an older version are dropped; a copy older than
  // what is held is ignored. Returns the copy made of Src, which outlives its
  // eviction while the caller holds it; null when the range cannot be cached.
  std::shared_ptr<const char[]> insert(uint64_t Key, uint64_t Version,
                                       int64_t Offset, const void *Src,
                                       uint64_t Size, int Owner) {
    if (!fits(Offset, Size))
      return nullptr;
    auto New = std::make_shared<Block>();
    New->Key = Key;
    New->Offset = Offset;
    New->Size = Size;
    New->Data = takeBuffer(Size);
    std::memcpy(New->Data.get(), Src, Size);
    std::shared_ptr<const char[]> Copy = New->Data;

    std::lock_guard<std::mutex> Guard(Lock);
    auto File = Files.find(Key);
    if (File != Files.end()) {
      if (File->second.Version > Version)
        return Copy;
      if (File->second.Version < Version) {
        dropFile(File);
      } else {
        auto &Ranges = File->second.Ranges;
        for (size_t I = 0; I < Ranges.size(); ++I)
          if ((*Ranges[I])->Offset == Offset && (*Ranges[I])->Size == Size) {
            // Same version, same range: same bytes.
            Lru.splice(Lru.begin(), Lru, Ranges[I]);
            return Copy;
          }
      }
    }
    while (Count.Bytes + Size > Capacity)
      evictOldest();
    FileEntry &Entry = Files[Key]; // after the evictions, which erase files
    Entry.Version = Version;
    Entry.Owner = Owner;
    Lru.push_front(std::move(New));
    Entry.Ranges.push_back(Lru.begin());
    Count.Bytes += Size;
    ++Count.Inserts;
    return Copy;
  }

  void drop(uint64_t Key) {
    std::lock_guard<std::mutex> Guard(Lock);
    auto File = Files.find(Key);
    if (File != Files.end())
      dropFile(File);
  }

  // Whether any range of the file is held, and the owner it was stored with.
  bool holds(uint64_t Key, int &OwnerOut) {
    std::lock_guard<std::mutex> Guard(Lock);
    auto File = Files.find(Key);
    if (File == Files.end())
      return false;
    OwnerOut = File->second.Owner;
    return true;
  }

  Counters counters() {
    std::lock_guard<std::mutex> Guard(Lock);
    return Count;
  }

private:
  struct Block {
    uint64_t Key = 0;
    int64_t Offset = 0;
    uint64_t Size = 0;
    std::shared_ptr<char[]> Data;
  };
  using LruList = std::list<std::shared_ptr<Block>>;
  struct FileEntry {
    uint64_t Version = 0;
    int Owner = -1;
    std::vector<LruList::iterator> Ranges;
  };
  using FileMap = std::unordered_map<uint64_t, FileEntry>;

  // Freed buffers of one size are reused: a fresh 4 MiB allocation costs more
  // in page faults than the copy into it.
  struct Pool {
    std::mutex Lock;
    uint64_t Size = 0;
    std::vector<std::unique_ptr<char[]>> Free;
  };
  static constexpr size_t MaxPooled = 64;

  std::shared_ptr<char[]> takeBuffer(uint64_t Size) {
    std::unique_ptr<char[]> Raw;
    {
      std::lock_guard<std::mutex> Guard(Buffers->Lock);
      if (Buffers->Size != Size) {
        Buffers->Free.clear();
        Buffers->Size = Size;
      } else if (!Buffers->Free.empty()) {
        Raw = std::move(Buffers->Free.back());
        Buffers->Free.pop_back();
      }
    }
    if (!Raw)
      Raw.reset(new char[Size]);
    return std::shared_ptr<char[]>(
        Raw.release(), [P = Buffers, Size](char *Data) {
          std::unique_ptr<char[]> Back(Data);
          std::lock_guard<std::mutex> Guard(P->Lock);
          if (P->Size == Size && P->Free.size() < MaxPooled)
            P->Free.push_back(std::move(Back));
        });
  }

  void dropFile(FileMap::iterator File) {
    for (auto It : File->second.Ranges) {
      Count.Bytes -= (*It)->Size;
      Lru.erase(It);
    }
    Files.erase(File);
  }

  void evictOldest() {
    auto Last = std::prev(Lru.end());
    auto File = Files.find((*Last)->Key);
    auto &Ranges = File->second.Ranges;
    for (size_t I = 0; I < Ranges.size(); ++I)
      if (Ranges[I] == Last) {
        Ranges.erase(Ranges.begin() + static_cast<long>(I));
        break;
      }
    Count.Bytes -= (*Last)->Size;
    ++Count.Evictions;
    Lru.erase(Last);
    if (Ranges.empty())
      Files.erase(File);
  }

  const uint64_t Capacity;
  const std::shared_ptr<Pool> Buffers = std::make_shared<Pool>();
  std::mutex Lock;
  LruList Lru;
  FileMap Files;
  Counters Count;
};

} // namespace ompfile

#endif // OMPFILE_TILE_CACHE_H
