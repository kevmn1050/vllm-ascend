// SPDX-License-Identifier: Apache-2.0
// C ABI for the AscendStore hf3fs client. Build with the same C++20 runtime as the 3FS SDK.
#include <KvCacheLib.h>

#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <vector>

namespace kv = hf3fs::kvcache::lib;

namespace {
enum Op : uint32_t { Check = 1, Read, Write, Remove };
constexpr size_t kErrorBytes = 512;

struct Item {
  const uint8_t *key;
  uint64_t keySize;
  const uint8_t *data;
  uint64_t size;
  int32_t code;
  int32_t missing;
  char error[192];
};

// Reverse destruction releases all slices/registration before freeing the host
// allocation and before the SDK client shuts down the global IB manager.
struct Context {
  std::shared_ptr<kv::KvCacheLibClient> client;
  std::shared_ptr<kv::KvCacheLibTable> table;
  std::unique_ptr<uint8_t[]> host;
  std::shared_ptr<kv::IoBufHandle> region;
  std::vector<std::shared_ptr<kv::IoBufHandle>> slots;
  size_t capacity;
  size_t stride;

  uint8_t *address(size_t i) { return host.get() + stride * i; }
};

void setError(char *dst, const kv::Status &status) {
  std::snprintf(dst, kErrorBytes, "3FS %d (%s): %s", status.code(),
                kv::describeErrorCode(status.code()).c_str(), status.message.c_str());
}

template <class Results>
int collect(const Results &results, Item *items, size_t count, char *error) {
  if (results.size() != count) {
    std::snprintf(error, kErrorBytes, "3FS returned %zu results, expected %zu", results.size(), count);
    return -1;
  }
  for (size_t i = 0; i < count; ++i) {
    auto &item = items[i];
    const auto &result = results[i];
    item.missing = 0;
    if (!result) {
      auto &status = result.error();
      item.code = status.code() ? status.code() : -1;
      // At 1ef19c8, KvCacheLib.cc synthesizes exactly this pair for a miss.
      // KvCacheRead.cc:506 also returns 7007 for a corrupt CR DataChunk.
      item.missing = item.code == 7007 && status.message == "blob not found";
      std::snprintf(item.error, sizeof(item.error), "%s: %s", kv::describeErrorCode(status.code()).c_str(),
                    status.message.c_str());
    } else {
      item.code = 0;
      if constexpr (requires { result->dataLength; }) item.size = result->dataLength;
    }
  }
  return 0;
}
}  // namespace

#if defined(_WIN32)
#define BRIDGE extern "C" __declspec(dllexport)
#else
#define BRIDGE extern "C" __attribute__((visibility("default")))
#endif

BRIDGE void *hf3fs_bridge_open(const char *launcher, const char *table, uint64_t capacity,
                               uint32_t slots, char *error) noexcept {
  try {
    if (!launcher || !*launcher || !table || !*table || !capacity || capacity > (64ULL << 20) ||
        !slots || slots > 256) {
      std::snprintf(error, kErrorBytes, "invalid launcher, table or buffer dimensions");
      return nullptr;
    }
    static std::once_flag once;
    std::call_once(once, kv::init);
    auto ctx = std::make_unique<Context>();
    auto opened = kv::KvCacheLibClient::createFromMgmtd(launcher, kv::RuntimeConfigType::KVCACHE, std::nullopt);
    if (!opened) {
      setError(error, opened.error());
      return nullptr;
    }
    ctx->client = std::move(*opened);
    auto t = ctx->client->open_table(table);
    if (!t) {
      setError(error, t.error());
      return nullptr;
    }
    ctx->table = std::move(*t);
    ctx->capacity = capacity;
    // Reserve space for parity (including the demo's 2+1 EC configuration).
    ctx->stride = ((capacity * 2 + 4095) / 4096) * 4096;
    size_t total = slots * ctx->stride;
    ctx->host.reset(new uint8_t[total]);
    ctx->region = ctx->client->register_io_buf(ctx->host.get(), total, -1);
    if (!ctx->region) {
      std::snprintf(error, kErrorBytes, "cannot register %zu bytes, check RDMA and memlock", total);
      return nullptr;
    }
    for (size_t i = 0; i < slots; ++i) {
      auto slice = ctx->client->sub_slice(*ctx->region, i * ctx->stride, ctx->stride);
      if (!slice) {
        std::snprintf(error, kErrorBytes, "RDMA sub_slice failed at %zu", i);
        return nullptr;
      }
      ctx->slots.push_back(std::move(slice));
    }
    return ctx.release();
  } catch (const std::exception &e) {
    std::snprintf(error, kErrorBytes, "SDK open: %s", e.what());
  } catch (...) {
    std::snprintf(error, kErrorBytes, "unknown SDK open exception");
  }
  return nullptr;
}

// Calls are serialized by the Python owner, including copying results out of
// the borrowed read buffers. No Python object is referenced after return.
BRIDGE int hf3fs_bridge_io(void *handle, uint32_t op, Item *items, size_t count,
                           uint64_t timeout, char *error) noexcept {
  try {
    auto *ctx = static_cast<Context *>(handle);
    if (!ctx || !count || !items || op < Check || op > Remove ||
        ((op == Read || op == Write) && count > ctx->slots.size())) {
      std::snprintf(error, kErrorBytes, "invalid batch");
      return -1;
    }
    std::vector<kv::BlobKey> keys;
    keys.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      const auto &item = items[i];
      if (!item.key || !item.keySize || item.keySize > UINT32_MAX || item.size > ctx->capacity ||
          (op == Write && item.size && !item.data)) {
        std::snprintf(error, kErrorBytes, "invalid item %zu", i);
        return -1;
      }
      kv::SmallBytesKey key(item.key, item.keySize);
      keys.push_back({key, key, 0});  // Each digest identifies an independent depth-zero root.
    }
    if (op == Check) return collect(ctx->table->check(keys.data(), count, timeout), items, count, error);
    if (op == Remove) return collect(ctx->table->remove(keys.data(), count, timeout), items, count, error);
    if (op == Write) {
      std::vector<kv::WriteRequest> requests(count);
      for (size_t i = 0; i < count; ++i) {
        if (items[i].size) std::memcpy(ctx->address(i), items[i].data, items[i].size);
        requests[i].key = std::move(keys[i]);
        requests[i].buf = ctx->slots[i];
        requests[i].dataLength = items[i].size;
      }
      return collect(ctx->table->write(requests.data(), count, timeout), items, count, error);
    }
    std::vector<kv::ReadRequest> requests(count);
    for (size_t i = 0; i < count; ++i) {
      requests[i] = {std::move(keys[i]), ctx->slots[i], items[i].size};
      items[i].data = ctx->address(i);
    }
    return collect(ctx->table->read(requests.data(), count, kv::ReadOptions::withTimeout(timeout)),
                   items, count, error);
  } catch (const std::exception &e) {
    std::snprintf(error, kErrorBytes, "SDK I/O: %s", e.what());
  } catch (...) {
    std::snprintf(error, kErrorBytes, "unknown SDK I/O exception");
  }
  return -1;
}

BRIDGE void hf3fs_bridge_close(void *handle) noexcept {
  delete static_cast<Context *>(handle);
}
