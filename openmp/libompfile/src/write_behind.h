#ifndef OMPFILE_WRITE_BEHIND_H
#define OMPFILE_WRITE_BEHIND_H

// The queue behind LIBOMPFILE_WRITE_BEHIND: whole writes that the issuing task
// no longer waits for, run in order by one worker thread. It knows nothing of
// files or versions; client_context.cpp announces a write on the headnode
// before enqueueing it, and the executor lands it and withdraws the
// announcement. One worker, so a process's writes to one file stay in order.

#include "ompfile_sched.h"
#include "ompfile_trace.h"
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

class WriteBehindQueue {
public:
  struct Item {
    std::string path;
    uint64_t path_key = 0;
    long offset = 0;
    size_t size = 0;
    std::shared_ptr<const char[]> data; // shared with the tile cache
    bool has_hint = false;
    ompfile::OmpFileIOHint hint{};
  };
  using Executor = std::function<int(const Item &)>;

  WriteBehindQueue() = default;
  ~WriteBehindQueue() { shutdown(); }
  WriteBehindQueue(const WriteBehindQueue &) = delete;
  WriteBehindQueue &operator=(const WriteBehindQueue &) = delete;

  void configure(Executor exec, size_t max_depth) {
    executor_ = std::move(exec);
    max_depth_ = max_depth ? max_depth : 1;
  }

  // Blocks while the queue is full. False only after shutdown.
  bool enqueue(Item item) {
    std::unique_lock<std::mutex> lock(mtx_);
    if (!stop_ && !worker_.joinable())
      worker_ = std::thread([this] {
        ompfile::trace::nameThisThread("ompfile-write-behind");
        run();
      });
    if (queue_.size() >= max_depth_)
      ++full_waits_;
    changed_.wait(lock, [&] { return stop_ || queue_.size() < max_depth_; });
    if (stop_)
      return false;
    queue_.push_back(std::move(item));
    ++enqueued_;
    changed_.notify_all();
    return true;
  }

  // Waits until everything queued so far has run. Returns the first failing
  // rc of the process's lifetime: the write that failed has already been
  // reported as done, so every later caller has to hear of it.
  int drain() {
    std::unique_lock<std::mutex> lock(mtx_);
    const uint64_t target = enqueued_;
    changed_.wait(lock, [&] { return completed_ >= target; });
    return error_;
  }

  int error() {
    std::lock_guard<std::mutex> lock(mtx_);
    return error_;
  }

  // Runs what is queued, then joins the worker.
  void shutdown() {
    {
      std::lock_guard<std::mutex> lock(mtx_);
      stop_ = true;
      changed_.notify_all();
    }
    if (worker_.joinable())
      worker_.join();
  }

  uint64_t completed() {
    std::lock_guard<std::mutex> lock(mtx_);
    return completed_;
  }
  uint64_t fullWaits() {
    std::lock_guard<std::mutex> lock(mtx_);
    return full_waits_;
  }

private:
  void run() {
    std::unique_lock<std::mutex> lock(mtx_);
    for (;;) {
      changed_.wait(lock, [&] { return stop_ || !queue_.empty(); });
      if (queue_.empty())
        return;
      Item item = std::move(queue_.front());
      queue_.pop_front();
      changed_.notify_all();
      lock.unlock();
      const int rc = executor_(item);
      item.data.reset();
      lock.lock();
      if (rc != 0 && error_ == 0)
        error_ = rc;
      ++completed_;
      changed_.notify_all();
    }
  }

  Executor executor_;
  std::mutex mtx_;
  std::condition_variable changed_;
  std::deque<Item> queue_;
  std::thread worker_;
  size_t max_depth_ = 1;
  bool stop_ = false;
  int error_ = 0;
  uint64_t enqueued_ = 0, completed_ = 0, full_waits_ = 0;
};

#endif // OMPFILE_WRITE_BEHIND_H
