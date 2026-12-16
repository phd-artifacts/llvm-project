// The versioned range cache in include/ompfile_tile_cache.h: a copy is served
// only at its own version, so an outdated one is never returned; capacity is
// held by LRU eviction; concurrent use never mixes versions.

#include "ompfile_test.h"
#include "ompfile_tile_cache.h"

#include <atomic>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

using ompfile::TileCache;

OMPFILE_TEST(tile_cache_disabled_holds_nothing) {
  TileCache C(0);
  char Out[4];
  int Owner = -1;
  C.insert(1, 1, 0, "abcd", 4, 0);
  OMPFILE_CHECK(!C.enabled());
  OMPFILE_CHECK(!C.lookup(1, 1, 0, Out, 4));
  OMPFILE_CHECK(!C.holds(1, Owner));
}

OMPFILE_TEST(tile_cache_serves_only_the_exact_version) {
  TileCache C(1024);
  char Out[4] = {};
  C.insert(1, 5, 0, "abcd", 4, 2);
  OMPFILE_CHECK(C.lookup(1, 5, 0, Out, 4));
  OMPFILE_CHECK(std::string(Out, 4) == "abcd");
  OMPFILE_CHECK(!C.lookup(1, 4, 0, Out, 4)); // newer than asked: kept
  OMPFILE_CHECK(C.lookup(1, 5, 0, Out, 4));
  OMPFILE_CHECK(!C.lookup(1, 6, 0, Out, 4)); // outdated: dropped
  OMPFILE_CHECK(!C.lookup(1, 5, 0, Out, 4));
  OMPFILE_CHECK_EQ(C.counters().Bytes, 0u);
}

OMPFILE_TEST(tile_cache_new_version_replaces_and_old_insert_is_ignored) {
  TileCache C(1024);
  char Out[4] = {};
  C.insert(1, 1, 0, "aaaa", 4, 0);
  C.insert(1, 1, 8, "bbbb", 4, 0);
  C.insert(1, 2, 0, "cccc", 4, 0);
  OMPFILE_CHECK(!C.lookup(1, 2, 8, Out, 4)); // version 1's other range
  C.insert(1, 1, 0, "aaaa", 4, 0);
  OMPFILE_CHECK(C.lookup(1, 2, 0, Out, 4));
  OMPFILE_CHECK(std::string(Out, 4) == "cccc");
}

OMPFILE_TEST(tile_cache_ranges) {
  TileCache C(1024);
  char Out[8] = {};
  C.insert(1, 0, 100, "abcdefgh", 8, 3);
  OMPFILE_CHECK(C.lookup(1, 0, 102, Out, 4));
  OMPFILE_CHECK(std::string(Out, 4) == "cdef");
  OMPFILE_CHECK(!C.lookup(1, 0, 99, Out, 4));
  OMPFILE_CHECK(!C.lookup(1, 0, 106, Out, 4));
  OMPFILE_CHECK(!C.lookup(2, 0, 100, Out, 4));
  int Owner = -1;
  OMPFILE_CHECK(C.holds(1, Owner));
  OMPFILE_CHECK_EQ(Owner, 3);
  C.drop(1);
  OMPFILE_CHECK(!C.holds(1, Owner));
}

OMPFILE_TEST(tile_cache_evicts_least_recently_used) {
  TileCache C(8);
  char Out[4];
  C.insert(1, 0, 0, "aaaa", 4, 0);
  C.insert(2, 0, 0, "bbbb", 4, 0);
  OMPFILE_CHECK(C.lookup(1, 0, 0, Out, 4));
  C.insert(3, 0, 0, "cccc", 4, 0);
  OMPFILE_CHECK(C.lookup(1, 0, 0, Out, 4));
  OMPFILE_CHECK(!C.lookup(2, 0, 0, Out, 4));
  OMPFILE_CHECK(C.lookup(3, 0, 0, Out, 4));
  C.insert(4, 0, 0, "ddddddddd", 9, 0); // larger than the cache
  OMPFILE_CHECK(C.lookup(3, 0, 0, Out, 4));
  OMPFILE_CHECK_EQ(C.counters().Evictions, 1u);
  OMPFILE_CHECK_EQ(C.counters().Bytes, 8u);
}

// Every block is filled with its version, so a hit that returned another
// version's bytes, or a torn copy, shows in the data.
OMPFILE_TEST(tile_cache_concurrent_versions_never_mix) {
  constexpr uint64_t Size = 4096;
  TileCache C(6 * Size); // smaller than the key space: evictions throughout
  std::atomic<uint64_t> Version[8] = {};
  std::atomic<int> Bad{0};
  std::vector<std::thread> Threads;
  for (int T = 0; T < 4; ++T)
    Threads.emplace_back([&, T] {
      std::vector<unsigned char> Buf(Size);
      for (int I = 0; I < 20000; ++I) {
        const uint64_t Key = static_cast<uint64_t>((I * 7 + T) % 8);
        if (I % 5 == T) {
          const uint64_t V = Version[Key].fetch_add(1) + 1;
          std::memset(Buf.data(), static_cast<int>(V & 0xff), Size);
          C.insert(Key + 1, V, 0, Buf.data(), Size, 0);
        } else {
          const uint64_t V = Version[Key].load();
          if (C.lookup(Key + 1, V, 0, Buf.data(), Size))
            for (unsigned char B : Buf)
              if (B != (V & 0xff)) {
                ++Bad;
                break;
              }
        }
      }
    });
  for (std::thread &T : Threads)
    T.join();
  OMPFILE_CHECK_EQ(Bad.load(), 0);
  OMPFILE_CHECK(C.counters().Hits > 0);
  OMPFILE_CHECK(C.counters().Bytes <= 6 * Size);
}
