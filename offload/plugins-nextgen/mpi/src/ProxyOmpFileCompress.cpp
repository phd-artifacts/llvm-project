//===-- ProxyOmpFileCompress.cpp - Proxy-side object compression -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// LIBOMPFILE_OPT_COMPRESS_LEVEL: the proxy stores a whole-object write (a
// write at offset 0 that covers the file) as a 32-byte header plus its zstd
// frame, keeps the file's logical size, and leaves the tail as a hole. A
// source read finds the header at offset 0, decompresses and returns the
// requested slice; any other write first expands the object back to raw.
// The application keeps issuing plain omp_file_* requests and never sees the
// format, which is the point: compression becomes runtime policy instead of
// code in the application (the storage-aware out-of-core Cholesky of
// Cusihuallpa et al., SBAC-PAD 2025, codes it in the application).
//
// LIBOMPFILE_OPT_COMPRESS_THREADS splits a large object into chunks that
// compress in parallel and are stored as concatenated zstd frames, which a
// single ZSTD_decompress call also accepts; a read walks the frames and
// decodes them in parallel. The codec otherwise runs inside the tile task's
// source I/O, on its critical path.
//
// libzstd is loaded with dlopen, so the proxy builds without its headers and
// a node without the library prints `enabled=0 reason=no-libzstd` instead of
// failing. A file written with compression on is only readable through the
// runtime with compression on.
//
//===----------------------------------------------------------------------===//

#include "ProxyOmpFile.h"

#include <dlfcn.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#include <algorithm>
#include <mutex>
#include <cstring>
#include <memory>
#include <new>
#include <pthread.h>
#include <type_traits>
#include <vector>

namespace {

constexpr char CompressMagic[8] = {'O', 'M', 'P', 'F', 'Z', 'S', 'T', '1'};

struct CompressHeader {
  char Magic[8];
  uint64_t RawSize;
  uint64_t StoredSize; // bytes of the zstd frame after the header
  uint64_t Reserved;   // zero
};
static_assert(sizeof(CompressHeader) == 32, "compress header is 32 bytes");

constexpr uint64_t HeaderBytes = sizeof(CompressHeader);

// Smallest chunk a parallel write splits off: below this a frame's fixed
// cost and a thread start outweigh the codec time saved.
constexpr uint64_t ChunkMinBytes = 256 * 1024;

// ZSTD_CONTENTSIZE_UNKNOWN and ZSTD_CONTENTSIZE_ERROR.
constexpr unsigned long long ContentSizeUnknown = 0ULL - 1;
constexpr unsigned long long ContentSizeError = 0ULL - 2;

// Runs Fn(I) for every I in [0, N): I = 0 on the calling thread, the others
// on short-lived threads. An index whose thread cannot start runs on the
// calling thread instead. pthread rather than std::thread: the plugin builds
// without exceptions, and pthread_create reports failure as a return code.
template <typename F> struct ChunkJob {
  F *Fn;
  size_t I;
  static void *entry(void *Arg) {
    ChunkJob *J = static_cast<ChunkJob *>(Arg);
    (*J->Fn)(J->I);
    return nullptr;
  }
};

template <typename F> void runChunks(size_t N, F &&Fn) {
  using Job = ChunkJob<std::remove_reference_t<F>>;
  std::vector<Job> Jobs(N > 1 ? N - 1 : 0);
  std::vector<pthread_t> Workers;
  Workers.reserve(Jobs.size());
  size_t Next = 1;
  for (; Next < N; ++Next) {
    Job &J = Jobs[Next - 1];
    J.Fn = &Fn;
    J.I = Next;
    pthread_t T;
    if (::pthread_create(&T, nullptr, &Job::entry, &J) != 0)
      break;
    Workers.push_back(T);
  }
  for (size_t I = Next; I < N; ++I)
    Fn(I);
  if (N > 0)
    Fn(0);
  for (pthread_t T : Workers)
    ::pthread_join(T, nullptr);
}

bool parseCompressHeader(const void *Data, uint64_t Avail,
                         CompressHeader &Out) {
  if (Avail < HeaderBytes)
    return false;
  std::memcpy(&Out, Data, HeaderBytes);
  return std::memcmp(Out.Magic, CompressMagic, sizeof(CompressMagic)) == 0 &&
         Out.Reserved == 0 && Out.StoredSize > 0 &&
         Out.StoredSize < Out.RawSize;
}

} // namespace

void ProxyOmpFile::initCompression() {
  const long long Level = OmpFileCompressLevel.get();
  if (Level <= 0)
    return;
  const char *Reason = nullptr;
  // The stage and the local-disjoint express paths copy raw byte ranges
  // around the source helpers, so they would split an object's frame.
  if (OmpFileStageMode != "off")
    Reason = "stage";
  else if (OmpFileLocalDisjointWrite || OmpFileLocalDisjointRead)
    Reason = "local-disjoint";
  if (!Reason) {
    void *Lib = ::dlopen("libzstd.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!Lib) {
      Reason = "no-libzstd";
    } else {
      Zstd.CompressBound = reinterpret_cast<size_t (*)(size_t)>(
          ::dlsym(Lib, "ZSTD_compressBound"));
      Zstd.Compress =
          reinterpret_cast<size_t (*)(void *, size_t, const void *, size_t,
                                      int)>(::dlsym(Lib, "ZSTD_compress"));
      Zstd.Decompress =
          reinterpret_cast<size_t (*)(void *, size_t, const void *, size_t)>(
              ::dlsym(Lib, "ZSTD_decompress"));
      Zstd.IsError =
          reinterpret_cast<unsigned (*)(size_t)>(::dlsym(Lib, "ZSTD_isError"));
      if (!Zstd.CompressBound || !Zstd.Compress || !Zstd.Decompress ||
          !Zstd.IsError)
        Reason = "libzstd-symbols";
      Zstd.FindFrameCompressedSize =
          reinterpret_cast<size_t (*)(const void *, size_t)>(
              ::dlsym(Lib, "ZSTD_findFrameCompressedSize"));
      Zstd.GetFrameContentSize =
          reinterpret_cast<unsigned long long (*)(const void *, size_t)>(
              ::dlsym(Lib, "ZSTD_getFrameContentSize"));
    }
  }
  if (Reason) {
    fprintf(stderr,
            "MPIProxyDevice --> OMPFile compress rank=%d enabled=0 "
            "reason=%s\n",
            EventSystem.LocalRank, Reason);
    return;
  }
  OmpFileCompressActive = true;
  fprintf(stderr,
          "MPIProxyDevice --> OMPFile compress rank=%d enabled=1 codec=zstd "
          "level=%lld min_bytes=%lld threads=%lld\n",
          EventSystem.LocalRank, Level,
          static_cast<long long>(OmpFileCompressMinBytes.get()),
          std::max<long long>(OmpFileCompressThreads.get(), 1));
}

// A descriptor to read a compressed object through: the fd itself, or a
// read-only reopen when the fd was opened write-only. -1 with ErrnoOut set
// when neither works; OwnedOut is the reopened fd to close, or -1.
int ProxyOmpFile::compressReadableFd(int Fd, int &OwnedOut, int &ErrnoOut) {
  OwnedOut = -1;
  const int Flags = ::fcntl(Fd, F_GETFL);
  if (Flags >= 0 && (Flags & O_ACCMODE) != O_WRONLY)
    return Fd;
  char Path[64];
  snprintf(Path, sizeof(Path), "/proc/self/fd/%d", Fd);
  const int Ro = ::open(Path, O_RDONLY | O_CLOEXEC);
  if (Ro < 0) {
    ErrnoOut = errno;
    return -1;
  }
  OwnedOut = Ro;
  return Ro;
}

// Reads the object's frame (the first PrefixLen bytes of the file are
// already in Prefix) and decompresses it into a RawSize buffer.
bool ProxyOmpFile::decodeCompressedObject(int Fd, const CompressHeaderView &H,
                                          const char *Prefix,
                                          uint64_t PrefixLen,
                                          std::unique_ptr<char[]> &RawOut,
                                          uint64_t *StoredReadOut,
                                          uint64_t *ElapsedUsOut,
                                          int &ErrnoOut) {
  const uint64_t FrameEnd = HeaderBytes + H.StoredSize;
  std::unique_ptr<char[]> Frame(new (std::nothrow) char[H.StoredSize]);
  RawOut.reset(new (std::nothrow) char[H.RawSize]);
  if (!Frame || !RawOut) {
    ErrnoOut = ENOMEM;
    return false;
  }
  uint64_t Have = 0;
  if (PrefixLen > HeaderBytes) {
    Have = std::min(PrefixLen, FrameEnd) - HeaderBytes;
    std::memcpy(Frame.get(), Prefix + HeaderBytes, Have);
  }
  if (Have < H.StoredSize) {
    uint64_t Got = 0, Us = 0;
    if (!preadFully(Fd, static_cast<int64_t>(HeaderBytes + Have),
                    Frame.get() + Have, H.StoredSize - Have, &Got, &Us,
                    ErrnoOut))
      return false;
    if (ElapsedUsOut)
      *ElapsedUsOut += Us;
    if (StoredReadOut)
      *StoredReadOut += Got;
    if (Got != H.StoredSize - Have) {
      ErrnoOut = EIO;
      return false;
    }
  }
  const auto Start = std::chrono::steady_clock::now();
  // Walk the frames; several frames with known sizes decode in parallel.
  const uint64_t Threads =
      static_cast<uint64_t>(std::max<long long>(OmpFileCompressThreads.get(), 1));
  struct Part {
    uint64_t In, InLen, Out, OutLen;
  };
  std::vector<Part> Parts;
  bool Split = Threads > 1 && Zstd.FindFrameCompressedSize &&
               Zstd.GetFrameContentSize;
  if (Split) {
    uint64_t In = 0, Out = 0;
    while (In < H.StoredSize) {
      const size_t Len = Zstd.FindFrameCompressedSize(Frame.get() + In,
                                                      H.StoredSize - In);
      if (Zstd.IsError(Len) || Len == 0) {
        Split = false;
        break;
      }
      const unsigned long long Content =
          Zstd.GetFrameContentSize(Frame.get() + In, Len);
      if (Content == ContentSizeUnknown || Content == ContentSizeError) {
        Split = false;
        break;
      }
      Parts.push_back({In, Len, Out, Content});
      In += Len;
      Out += Content;
    }
    Split = Split && Parts.size() > 1 && Out == H.RawSize;
  }
  bool Ok = true;
  if (!Split) {
    const size_t Out =
        Zstd.Decompress(RawOut.get(), H.RawSize, Frame.get(), H.StoredSize);
    Ok = !Zstd.IsError(Out) && Out == H.RawSize;
  } else {
    const size_t Workers =
        static_cast<size_t>(std::min<uint64_t>(Threads, Parts.size()));
    std::vector<char> Bad(Workers, 0);
    runChunks(Workers, [&](size_t W) {
      for (size_t I = W; I < Parts.size(); I += Workers) {
        const Part &P = Parts[I];
        const size_t Got = Zstd.Decompress(RawOut.get() + P.Out, P.OutLen,
                                           Frame.get() + P.In, P.InLen);
        if (Zstd.IsError(Got) || Got != P.OutLen)
          Bad[W] = 1;
      }
    });
    for (char B : Bad)
      Ok = Ok && !B;
  }
  OmpFileStatsDecompressUs.fetch_add(
      elapsedMicros(Start, std::chrono::steady_clock::now()),
      std::memory_order_relaxed);
  if (!Ok) {
    ErrnoOut = EIO;
    return false;
  }
  return true;
}

// The lock key is the inode only. statx asks for nothing else, so on NFS it
// does not flush dirty pages or revalidate size and times the way a full
// fstat can; it runs on every compressed read and write.
std::shared_ptr<ProxyOmpFile::CompressObject>
ProxyOmpFile::compressLockFor(int Fd) {
  dev_t Dev = 0;
  ino_t Ino = 0;
#if defined(STATX_INO)
  struct statx Sx;
  if (::statx(Fd, "", AT_EMPTY_PATH, STATX_INO, &Sx) == 0 &&
      (Sx.stx_mask & STATX_INO)) {
    Dev = makedev(Sx.stx_dev_major, Sx.stx_dev_minor);
    Ino = static_cast<ino_t>(Sx.stx_ino);
  } else
#endif
  {
    struct stat St;
    if (::fstat(Fd, &St) != 0)
      return nullptr;
    Dev = St.st_dev;
    Ino = St.st_ino;
  }
  const std::lock_guard<std::mutex> Lock(OmpFileCompressLockMutex);
  auto &Slot = OmpFileCompressLocks[{Dev, Ino}];
  if (!Slot)
    Slot = std::make_shared<CompressObject>();
  return Slot;
}

bool ProxyOmpFile::sourcePread(int Fd, int64_t Offset, void *Buffer,
                               uint64_t Size, uint64_t *BytesReadOut,
                               uint64_t *ElapsedUsOut, int &ErrnoOut) {
  if (!OmpFileCompressActive || Size == 0 || Offset < 0)
    return preadFully(Fd, Offset, Buffer, Size, BytesReadOut, ElapsedUsOut,
                      ErrnoOut);
  const std::shared_ptr<CompressObject> Object = compressLockFor(Fd);
  std::unique_lock<std::mutex> Held;
  if (Object)
    Held = std::unique_lock<std::mutex>(Object->M);
  ErrnoOut = 0;
  if (BytesReadOut)
    *BytesReadOut = 0;
  if (ElapsedUsOut)
    *ElapsedUsOut = 0;

  // The header sits at offset 0. A read from 0 brings it in with the data;
  // any other read looks at it first.
  char HeaderBuf[HeaderBytes];
  const char *Prefix = nullptr;
  uint64_t PrefixLen = 0, Us = 0;
  // A whole-object read of an object whose stored size this proxy knows asks
  // for that many bytes only; a stale guess is corrected below (a longer
  // frame is read on by decodeCompressedObject, a raw file is read on here).
  uint64_t ReadLen = Size;
  if (Offset == 0 && Size >= HeaderBytes) {
    if (Object && Object->StoredBytes >= HeaderBytes &&
        Object->StoredBytes < Size)
      ReadLen = Object->StoredBytes;
    if (!preadFully(Fd, 0, Buffer, ReadLen, &PrefixLen, &Us, ErrnoOut))
      return false;
    Prefix = static_cast<const char *>(Buffer);
  } else {
    if (!preadFully(Fd, 0, HeaderBuf, HeaderBytes, &PrefixLen, &Us, ErrnoOut))
      return false;
    Prefix = HeaderBuf;
  }
  if (ElapsedUsOut)
    *ElapsedUsOut = Us;
  CompressHeader H;
  if (!parseCompressHeader(Prefix, PrefixLen, H)) {
    if (Object)
      Object->StoredBytes = 0;
    if (Prefix == Buffer) {
      // Raw after all: read on past a stored-size guess that fell short.
      if (PrefixLen == ReadLen && ReadLen < Size) {
        uint64_t More = 0, MoreUs = 0;
        if (!preadFully(Fd, static_cast<int64_t>(ReadLen),
                        static_cast<char *>(Buffer) + ReadLen, Size - ReadLen,
                        &More, &MoreUs, ErrnoOut))
          return false;
        PrefixLen += More;
        if (ElapsedUsOut)
          *ElapsedUsOut += MoreUs;
      }
      if (BytesReadOut)
        *BytesReadOut = PrefixLen;
      return true;
    }
    uint64_t RawUs = 0;
    const bool Ok = preadFully(Fd, Offset, Buffer, Size, BytesReadOut, &RawUs,
                               ErrnoOut);
    if (ElapsedUsOut)
      *ElapsedUsOut += RawUs;
    return Ok;
  }

  if (Object)
    Object->StoredBytes = HeaderBytes + H.StoredSize;
  uint64_t StoredRead = std::min(PrefixLen, HeaderBytes + H.StoredSize);
  std::unique_ptr<char[]> Raw;
  const CompressHeaderView View{H.RawSize, H.StoredSize};
  if (!decodeCompressedObject(Fd, View, Prefix, PrefixLen, Raw, &StoredRead,
                              ElapsedUsOut, ErrnoOut))
    return false;
  uint64_t Copied = 0;
  if (static_cast<uint64_t>(Offset) < H.RawSize) {
    Copied = std::min(Size, H.RawSize - static_cast<uint64_t>(Offset));
    std::memcpy(Buffer, Raw.get() + Offset, Copied);
  }
  if (BytesReadOut)
    *BytesReadOut = Copied;
  OmpFileStatsDecompressReads.fetch_add(1, std::memory_order_relaxed);
  OmpFileStatsDecompressStoredBytes.fetch_add(StoredRead,
                                              std::memory_order_relaxed);
  return true;
}

// Rewrites a compressed object as raw bytes, so a write that is not a whole
// object lands in the layout it addresses. A raw file is left alone.
bool ProxyOmpFile::expandCompressedObject(int Fd, int &ErrnoOut) {
  int Owned = -1;
  const int ReadFd = compressReadableFd(Fd, Owned, ErrnoOut);
  if (ReadFd < 0)
    return false;
  auto CloseOwned = [&] {
    if (Owned >= 0)
      ::close(Owned);
  };
  char HeaderBuf[HeaderBytes];
  uint64_t Got = 0, Us = 0;
  if (!preadFully(ReadFd, 0, HeaderBuf, HeaderBytes, &Got, &Us, ErrnoOut)) {
    CloseOwned();
    return false;
  }
  CompressHeader H;
  if (!parseCompressHeader(HeaderBuf, Got, H)) {
    CloseOwned();
    return true;
  }
  std::unique_ptr<char[]> Raw;
  const CompressHeaderView View{H.RawSize, H.StoredSize};
  const bool Decoded = decodeCompressedObject(ReadFd, View, HeaderBuf, Got,
                                              Raw, nullptr, nullptr, ErrnoOut);
  CloseOwned();
  if (!Decoded)
    return false;
  uint64_t Written = 0;
  if (!pwriteFully(Fd, 0, Raw.get(), H.RawSize, &Written, &Us, ErrnoOut))
    return false;
  OmpFileStatsCompressExpansions.fetch_add(1, std::memory_order_relaxed);
  return true;
}

bool ProxyOmpFile::sourcePwrite(int Fd, int64_t Offset, const void *Buffer,
                                uint64_t Size, uint64_t *BytesWrittenOut,
                                uint64_t *ElapsedUsOut, int &ErrnoOut) {
  if (!OmpFileCompressActive || Size == 0 || Offset < 0)
    return pwriteFully(Fd, Offset, Buffer, Size, BytesWrittenOut, ElapsedUsOut,
                       ErrnoOut);
  const std::shared_ptr<CompressObject> Object = compressLockFor(Fd);
  std::unique_lock<std::mutex> Held;
  if (Object)
    Held = std::unique_lock<std::mutex>(Object->M);
  ErrnoOut = 0;
  if (BytesWrittenOut)
    *BytesWrittenOut = 0;
  if (ElapsedUsOut)
    *ElapsedUsOut = 0;
  struct stat St;
  if (::fstat(Fd, &St) != 0) {
    ErrnoOut = errno;
    return false;
  }
  const uint64_t FileSize = static_cast<uint64_t>(St.st_size);
  const uint64_t MinBytes =
      static_cast<uint64_t>(std::max<long long>(OmpFileCompressMinBytes.get(),
                                                HeaderBytes + 1));
  const bool WholeObject = Offset == 0 && FileSize <= Size && Size >= MinBytes;
  if (!WholeObject) {
    OmpFileStatsCompressSkipped.fetch_add(1, std::memory_order_relaxed);
    if (Object) {
      Object->TailHole = false;
      Object->StoredBytes = 0;
    }
    if (!expandCompressedObject(Fd, ErrnoOut))
      return false;
    return pwriteFully(Fd, Offset, Buffer, Size, BytesWrittenOut,
                       ElapsedUsOut, ErrnoOut);
  }

  // Split into up to COMPRESS_THREADS chunks of at least ChunkMinBytes; each
  // compresses into its own bound-sized slot of Out, then the frames are
  // packed together (concatenated frames are one valid zstd stream).
  const uint64_t Threads =
      static_cast<uint64_t>(std::max<long long>(OmpFileCompressThreads.get(), 1));
  const size_t Chunks = static_cast<size_t>(
      std::min<uint64_t>(Threads, std::max<uint64_t>(Size / ChunkMinBytes, 1)));
  const uint64_t ChunkBytes = (Size + Chunks - 1) / Chunks;
  std::vector<uint64_t> Slot(Chunks + 1, 0); // slot offsets past the header
  std::vector<size_t> FrameLen(Chunks, 0);
  for (size_t I = 0; I < Chunks; ++I) {
    const uint64_t Off = I * ChunkBytes;
    const uint64_t Len = Off < Size ? std::min(ChunkBytes, Size - Off) : 0;
    Slot[I + 1] = Slot[I] + Zstd.CompressBound(static_cast<size_t>(Len));
  }
  std::unique_ptr<char[]> Out(new (std::nothrow)
                                  char[HeaderBytes + Slot[Chunks]]);
  size_t Frame = 0;
  bool Compressed = false;
  if (Out) {
    const auto Start = std::chrono::steady_clock::now();
    const int Level = static_cast<int>(OmpFileCompressLevel.get());
    runChunks(Chunks, [&](size_t I) {
      const uint64_t Off = I * ChunkBytes;
      const uint64_t Len = Off < Size ? std::min(ChunkBytes, Size - Off) : 0;
      FrameLen[I] = Zstd.Compress(
          Out.get() + HeaderBytes + Slot[I], Slot[I + 1] - Slot[I],
          static_cast<const char *>(Buffer) + Off, static_cast<size_t>(Len),
          Level);
    });
    Compressed = true;
    for (size_t I = 0; I < Chunks; ++I) {
      if (Zstd.IsError(FrameLen[I])) {
        Compressed = false;
        break;
      }
      // Slots are packed in order, so the move is always downwards.
      if (Frame != Slot[I])
        std::memmove(Out.get() + HeaderBytes + Frame,
                     Out.get() + HeaderBytes + Slot[I], FrameLen[I]);
      Frame += FrameLen[I];
    }
    OmpFileStatsCompressUs.fetch_add(
        elapsedMicros(Start, std::chrono::steady_clock::now()),
        std::memory_order_relaxed);
    Compressed = Compressed && HeaderBytes + Frame < Size;
  }
  if (!Compressed) {
    // Not worth it (or no memory): a raw whole-object write replaces any
    // earlier header, since it covers offset 0 and the file's whole size.
    OmpFileStatsCompressSkipped.fetch_add(1, std::memory_order_relaxed);
    if (Object) {
      Object->TailHole = false;
      Object->StoredBytes = 0;
    }
    return pwriteFully(Fd, Offset, Buffer, Size, BytesWrittenOut,
                       ElapsedUsOut, ErrnoOut);
  }

  CompressHeader H;
  std::memcpy(H.Magic, CompressMagic, sizeof(CompressMagic));
  H.RawSize = Size;
  H.StoredSize = Frame;
  H.Reserved = 0;
  std::memcpy(Out.get(), &H, HeaderBytes);
  const uint64_t Stored = HeaderBytes + Frame;
  uint64_t Written = 0, Us = 0;
  const bool Ok = pwriteFully(Fd, 0, Out.get(), Stored, &Written, &Us, ErrnoOut);
  if (ElapsedUsOut)
    *ElapsedUsOut = Us;
  if (!Ok)
    return false;
  // Old bytes past the frame are dead. Punch them the first time this proxy
  // stores the object compressed; later rewrites find the tail already a
  // hole (TailHole) and skip a filesystem round trip per write. A file this
  // proxy never punched but that is sparse anyway (created by a compressed
  // write, or punched by an earlier owner) costs one punch. When a frame
  // shrinks, the bytes between it and the previous frame stay allocated
  // until the next raw write; they are never read.
#if defined(FALLOC_FL_PUNCH_HOLE) && defined(FALLOC_FL_KEEP_SIZE)
  if (FileSize > Stored && !(Object && Object->TailHole)) {
    (void)::fallocate(Fd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE,
                      static_cast<off_t>(Stored),
                      static_cast<off_t>(FileSize - Stored));
    OmpFileStatsCompressPunches.fetch_add(1, std::memory_order_relaxed);
  }
#endif
  if (Object) {
    Object->TailHole = true;
    Object->StoredBytes = Stored;
  }
  // Restore the logical size so EOF and size queries see Size.
  if (FileSize < Size && ::ftruncate(Fd, static_cast<off_t>(Size)) != 0) {
    ErrnoOut = errno;
    return false;
  }
  OmpFileStatsCompressWrites.fetch_add(1, std::memory_order_relaxed);
  OmpFileStatsCompressRawBytes.fetch_add(Size, std::memory_order_relaxed);
  OmpFileStatsCompressStoredBytes.fetch_add(Stored, std::memory_order_relaxed);
  if (BytesWrittenOut)
    *BytesWrittenOut = Size;
  return true;
}
