// SPDX-License-Identifier: Apache-2.0
// The Python owner drains all outstanding transfers before resizing or closing a session.
#include <KvCacheLib.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

// Optional ELF symbol from deepseek-ai/3FS#498. Stock SDKs leave it unresolved.
namespace hf3fs::kvcache::lib {
std::shared_ptr<IoBufHandle> allocateLocal(KvCacheLibClient&, size_t, uint8_t**) __attribute__((weak));
}

namespace {
using namespace hf3fs::kvcache::lib;
constexpr uint64_t timeoutUs = 15000000;
constexpr size_t maxBatchObjects = 16;
constexpr size_t maxBatchSlots = 2 * maxBatchObjects; // One bank for SDK IO and one for NPU copies.
// The SDK stores parity after the k padded data fragments, including on
// recovery reads. The key, payload length and bytes copied to the NPU stay unchanged.
constexpr size_t wholeBlockBytes(size_t bytes) {
#ifdef THREEFS_EC_4_2
    const size_t fragment = bytes / 4 + (bytes % 4 != 0);
    if (fragment > std::numeric_limits<size_t>::max() / 6) throw std::overflow_error("3FS EC buffer overflow");
    return fragment * 6;
#else
    return bytes;
#endif
}
#ifdef THREEFS_EC_4_2
static_assert(wholeBlockBytes(262144) == 393216 && wholeBlockBytes(262145) == 393222);
#endif
struct Session {
    std::shared_ptr<KvCacheLibClient> client;
    std::shared_ptr<KvCacheLibTable> table;
    std::unique_ptr<uint8_t[]> data;
    std::shared_ptr<IoBufHandle> registration;
    uint8_t* shared = nullptr;
    size_t capacity = 0;
    size_t payloadCapacity = 0;
    size_t batchSlots = 0;
    size_t batchMaxBytes = 0;

    ~Session() {
        registration.reset();
        table.reset();
        if (client) client->shutdown();
    }
    void reserve(size_t bytes) {
        if (capacity >= bytes) return;
        const char* path = std::getenv("HF3FS_LOCAL_SHM_FILE");
        if (shared) throw std::runtime_error("cannot resize a published 3FS mapping");
        if (!capacity && path && *path) {
            if (allocateLocal) {
                // A small first PUT can precede a full wave of 16 x 16 MiB reads.
                constexpr size_t wave = 16UL * (16UL << 20);
                const size_t size = bytes < wave ? wave : bytes;
                uint8_t* ptr = nullptr;
                auto mr = allocateLocal(*client, size, &ptr);
                if (!mr || !ptr) throw std::runtime_error("3FS local SHM allocation failed");
                registration = std::move(mr);
                shared = ptr;
                capacity = size;
                return;
            }
            std::fprintf(stderr, "ThreeFS: SDK lacks allocateLocal, using registered RDMA buffers\n");
        }
        auto next = std::make_unique<uint8_t[]>(bytes);
        auto mr = client->register_io_buf(next.get(), bytes, 0);
        if (!mr) throw std::runtime_error("3FS host registration failed");
        registration = std::move(mr);
        data = std::move(next);
        capacity = bytes;
    }
};
BlobKey blob(const char* name) {
    SmallBytesKey key(reinterpret_cast<const uint8_t*>(name), std::strlen(name));
    return {key, key, 0}; // Each whole-block object is an independent tree.
}
template<class Request>
std::vector<Request> batchRequests(Session* s, const char** names, const size_t* sizes, size_t start, size_t count) {
    const size_t stride = wholeBlockBytes(s->batchMaxBytes);
    std::vector<Request> ops(count);
    for (size_t i = 0; i < count; ++i) {
        if (!names[i] || !*names[i] || !sizes[i] || sizes[i] > s->batchMaxBytes)
            throw std::invalid_argument("invalid 3FS batch item");
        auto& op = ops[i];
        op.key = blob(names[i]);
        op.dataLength = sizes[i];
        // The SDK may write parity even during a recovery read. Give each key its own
        // exact registered extent, never the trailing space in the bank or next slot.
        op.buf = s->client->sub_slice(*s->registration, (start + i) * stride, wholeBlockBytes(sizes[i]));
        if (!op.buf) throw std::runtime_error("invalid 3FS batch slice");
    }
    return ops;
}
template<class F>
int checked(F fn) noexcept {
    try {
        fn();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ThreeFS: %s\n", e.what());
    } catch (...) {
        std::fprintf(stderr, "ThreeFS: unknown SDK exception\n");
    }
    return -1;
}
} // namespace
extern "C" {
int three_open(const char* config, const char* table, Session** out) {
    return checked([&] {
        static std::once_flag once;
        std::call_once(once, [] { hf3fs::kvcache::lib::init(); });
        auto s = std::make_unique<Session>();
        auto c = KvCacheLibClient::createFromMgmtd(config, RuntimeConfigType::KVCACHE, std::nullopt);
        if (!c) throw std::runtime_error(c.error().describe());
        s->client = c.value();
        auto t = s->client->open_table(table);
        if (!t) throw std::runtime_error(t.error().describe());
        s->table = t.value();
        *out = s.release();
    });
}
void three_close(Session* s) { delete s; }

int three_check(Session* s, const char** names, size_t n, int* hits) {
    return checked([&] {
        std::vector<BlobKey> keys;
        for (size_t i = 0; i < n; ++i) keys.push_back(blob(names[i]));
        auto results = s->table->check(keys.data(), n, timeoutUs);
        if (results.size() != n) throw std::runtime_error("short check response");
        for (size_t i = 0; i < n; ++i) {
            if (!results[i] && describeErrorCode(results[i].error().code()).find("ChunkNotFound") == std::string::npos)
                throw std::runtime_error(results[i].error().describe());
            hits[i] = results[i] ? 1 : 0;
        }
    });
}
int three_buffer(Session* s, size_t bytes, void** ptr) {
    return checked([&] {
        s->batchSlots = 0;
        if (!bytes) throw std::runtime_error("empty 3FS buffer");
        s->reserve(wholeBlockBytes(bytes));
        s->payloadCapacity = bytes;
        *ptr = s->shared ? s->shared : s->data.get();
    });
}
int three_batch_buffer(Session* s, size_t maxBytes, size_t slots, void** ptr, size_t* stride) {
    return checked([&] {
        if (!s) throw std::invalid_argument("missing 3FS session");
        s->payloadCapacity = s->batchSlots = 0;
        if (!ptr || !stride || !maxBytes || !slots || slots > maxBatchSlots)
            throw std::invalid_argument("invalid 3FS batch dimensions");
        const size_t extent = wholeBlockBytes(maxBytes);
        if (extent > std::numeric_limits<size_t>::max() / slots)
            throw std::overflow_error("3FS batch buffer overflow");
        s->reserve(slots * extent);
        s->batchSlots = slots;
        s->batchMaxBytes = maxBytes;
        *ptr = s->shared ? s->shared : s->data.get();
        *stride = extent;
    });
}
// Arrays are relative to this batch. Only the buffer offset uses the absolute slot index.
// A nonzero return invalidates the whole batch, otherwise inspect each result in key order.
int three_batch_io(Session* s, const char** names, const size_t* sizes, size_t start, size_t count,
                   int put, int* results) {
    return checked([&] {
        if (!count || count > maxBatchObjects || !results) throw std::invalid_argument("invalid 3FS batch size");
        std::fill_n(results, count, -1);
        if (!s || !names || !sizes || start >= s->batchSlots || count > s->batchSlots - start ||
            (put != 0 && put != 1))
            throw std::invalid_argument("invalid 3FS batch transfer");
        if (put) {
            auto ops = batchRequests<WriteRequest>(s, names, sizes, start, count);
            auto items = s->table->write(ops.data(), count, timeoutUs);
            if (items.size() != count) throw std::runtime_error("wrong 3FS batch write response count");
            for (size_t i = 0; i < count; ++i) {
                if (items[i].isOK()) results[i] = 0;
                else std::fprintf(stderr, "ThreeFS: write item %zu: %s\n", i, items[i].describe().c_str());
            }
        } else {
            auto ops = batchRequests<ReadRequest>(s, names, sizes, start, count);
            auto items = s->table->read(ops.data(), count, ReadOptions::withTimeout(timeoutUs));
            if (items.size() != count) throw std::runtime_error("wrong 3FS batch read response count");
            for (size_t i = 0; i < count; ++i) {
                if (!items[i]) {
                    std::fprintf(stderr, "ThreeFS: read item %zu: %s\n", i, items[i].error().describe().c_str());
                } else if (items[i]->dataLength != sizes[i]) {
                    std::fprintf(stderr, "ThreeFS: read item %zu: KV size mismatch\n", i);
                } else {
                    results[i] = 0;
                }
            }
        }
    });
}
static int transfer(Session* s, const char* name, size_t offset, size_t bytes, int put, bool wholeBlock) {
    return checked([&] {
        if (!bytes || offset >= s->payloadCapacity || bytes > s->payloadCapacity - offset)
            throw std::runtime_error("bad transfer size");
        // Never let a sliced request use another request's data for parity.
        const size_t extent = wholeBlock ? wholeBlockBytes(bytes) : bytes;
        if (extent > s->capacity - offset) throw std::runtime_error("bad registered extent");
        auto buf = extent == s->capacity ? s->registration : s->client->sub_slice(*s->registration, offset, extent);
        if (!buf) throw std::runtime_error("invalid host buffer slice");
        if (put) {
            WriteRequest op;
            op.key = blob(name);
            op.dataLength = bytes;
            op.buf = buf;
            auto r = s->table->write(&op, 1, timeoutUs);
            if (r.size() != 1) throw std::runtime_error("short write response");
            if (!r[0].isOK()) throw std::runtime_error(r[0].describe());
        } else {
            ReadRequest op;
            op.key = blob(name);
            op.dataLength = bytes;
            op.buf = buf;
            auto r = s->table->read(&op, 1, ReadOptions::withTimeout(timeoutUs));
            if (r.size() != 1) throw std::runtime_error("short read response");
            if (!r[0]) throw std::runtime_error(r[0].error().describe());
            if (r[0]->dataLength != bytes) throw std::runtime_error("KV size mismatch");
        }
    });
}
int three_transfer(Session* s, const char* name, size_t offset, size_t bytes, int put) {
    return transfer(s, name, offset, bytes, put, false);
}
int three_io(Session* s, const char* name, size_t bytes, int put) {
    return transfer(s, name, 0, bytes, put, true);
}
}
