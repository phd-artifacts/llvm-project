// The queue behind LIBOMPFILE_WRITE_BEHIND (src/write_behind.h): order, the
// depth bound, drain, the sticky error, and shutdown running what is queued.

#include "write_behind.h"
#include "ompfile_test.h"

#include <atomic>
#include <chrono>
#include <thread>
#include <vector>

static WriteBehindQueue::Item itemAt(long Offset) {
  WriteBehindQueue::Item Item;
  Item.offset = Offset;
  return Item;
}

OMPFILE_TEST(write_behind_runs_in_order_and_drain_waits) {
  std::vector<long> Seen; // worker only, read after drain
  WriteBehindQueue Q;
  Q.configure(
      [&](const WriteBehindQueue::Item &Item) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        Seen.push_back(Item.offset);
        return 0;
      },
      2);
  OMPFILE_CHECK_EQ(Q.drain(), 0); // nothing queued, no worker yet
  for (long I = 0; I < 20; ++I)
    OMPFILE_CHECK(Q.enqueue(itemAt(I)));
  OMPFILE_CHECK_EQ(Q.drain(), 0);
  OMPFILE_CHECK_EQ(Seen.size(), size_t(20));
  for (size_t I = 0; I < Seen.size(); ++I)
    OMPFILE_CHECK_EQ(Seen[I], static_cast<long>(I));
  OMPFILE_CHECK(Q.fullWaits() > 0);
}

OMPFILE_TEST(write_behind_error_is_sticky) {
  WriteBehindQueue Q;
  Q.configure([](const WriteBehindQueue::Item &Item) {
    return Item.offset == 1 ? -5 : 0;
  }, 4);
  for (long I = 0; I < 3; ++I)
    OMPFILE_CHECK(Q.enqueue(itemAt(I)));
  OMPFILE_CHECK_EQ(Q.drain(), -5);
  OMPFILE_CHECK(Q.enqueue(itemAt(0)));
  OMPFILE_CHECK_EQ(Q.drain(), -5);
}

OMPFILE_TEST(write_behind_shutdown_runs_the_queue_then_refuses) {
  std::atomic<int> Ran{0};
  WriteBehindQueue Q;
  Q.configure([&](const WriteBehindQueue::Item &) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    ++Ran;
    return 0;
  }, 8);
  for (long I = 0; I < 8; ++I)
    OMPFILE_CHECK(Q.enqueue(itemAt(I)));
  Q.shutdown();
  OMPFILE_CHECK_EQ(Ran.load(), 8);
  OMPFILE_CHECK(!Q.enqueue(itemAt(9)));
}
