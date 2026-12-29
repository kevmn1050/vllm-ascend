// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
/* Offline test with 3FS sources and no RDMA devices or running cluster. From the repo root:
   sdk="$THREEFS_SRC/src/client/kvcache/lib"
   c++ -std=c++20 -DTHREEFS_EC_4_2 -I"$sdk" -I"$THREEFS_SRC/src" "$sdk/SmallBytesKey.cc" \
       tests/ut/distributed/ascend_store/threefs_bridge.cpp -o /tmp/threefs_test && /tmp/threefs_test
   Omit -DTHREEFS_EC_4_2 to exercise plain replication.
*/
#ifdef NDEBUG
  #error Compile this test with assertions enabled.
#endif
#include <cassert>
#include "../../../../csrc/threefs/bridge.cpp"

namespace hf3fs::kvcache::lib {
// Link the public SDK declarations to a memory-backed registration and a recording table.
struct IoBufHandle {
  uint8_t* ptr;
  size_t len;
};
std::shared_ptr<IoBufHandle> KvCacheLibClient::register_io_buf(uint8_t* ptr, size_t len, int) const {
  return std::make_shared<IoBufHandle>(ptr, len);
}
std::shared_ptr<IoBufHandle> KvCacheLibClient::sub_slice(const IoBufHandle& buf, uint64_t off, uint64_t len) const {
  assert(off <= buf.len && len <= buf.len - off);
  return register_io_buf(buf.ptr + off, len, 0);
}
void init() {}
std::string describeErrorCode(int32_t code) { return std::to_string(code); }

struct Table : KvCacheLibTable {
  std::string id{"test"};
  const std::string& name() const override { return id; }
  std::vector<Result<ReadResponse>> check(const BlobKey*, size_t, uint64_t) override { return {}; }
  std::vector<Status> remove(const BlobKey*, size_t, uint64_t) override { return {}; }
  std::vector<Status> write(WriteRequest* ops, size_t n, uint64_t) override {
    assert(n == 3);
    for (size_t i = 0; i < n; ++i) {
      auto& op = ops[i];
      assert(op.key.key.data()[0] == 'a' + i && op.dataLength == 5 - i);
      assert(op.buf->ptr[0] == i + 1);
      assert(op.buf->len == wholeBlockBytes(5 - i));
    }
    return {Status::ok(), Status{1, "item error"}, Status::ok()};
  }
  std::vector<Result<ReadResponse>> read(ReadRequest* ops, size_t n, const ReadOptions&) override {
    if (n == 1) return {};  // Short response.
    assert(n == 3);
    for (size_t i = 0; i < n; ++i) {
      assert(ops[i].buf->len == wholeBlockBytes(5 - i));
      std::memset(ops[i].buf->ptr, i + 1, ops[i].buf->len);  // Also touch parity scratch.
    }
    return {ReadResponse{{}, 5}, Status{1, "item error"}, ReadResponse{{}, 2}};
  }
};
struct Client : KvCacheLibClient {
  Result<std::shared_ptr<KvCacheLibTable>> open_table(const std::string&) override {
    return std::shared_ptr<KvCacheLibTable>(std::make_shared<Table>());
  }
  std::string app_config() const override { return {}; }
  void shutdown() override {}
};
Result<std::shared_ptr<KvCacheLibClient>> KvCacheLibClient::createFromMgmtd(const std::string&, RuntimeConfigType,
                                                                            const std::optional<NumaConfig>&) {
  return std::shared_ptr<KvCacheLibClient>(std::make_shared<Client>());
}
}  // namespace hf3fs::kvcache::lib

int main() {
  Session* session{};
  assert(three_open("test", "test", &session) == 0);
  void* base{};
  size_t stride{};
  assert(three_batch_buffer(session, SIZE_MAX / 2, 4, &base, &stride) != 0);
  assert(three_batch_buffer(session, 5, 33, &base, &stride) != 0);
  assert(three_batch_buffer(session, 5, 6, &base, &stride) == 0);
#ifdef THREEFS_EC_4_2
  assert(stride == 12);
#else
  assert(stride == 5);
#endif
  auto* data = static_cast<uint8_t*>(base);
  const char* keys[] = {"a", "b", "c"};
  size_t sizes[] = {5, 4, 3};
  int rc[3]{};
  std::memset(data, 42, stride * 6);
  assert(three_batch_io(session, keys, sizes, 3, 3, 0, rc) == 0);
  assert(rc[0] == 0 && rc[1] == -1 && rc[2] == -1);  // Error and wrong size stay per-item.
  for (size_t i = 0; i < 3 * stride; ++i) assert(data[i] == 42);
  assert(three_batch_io(session, keys, sizes, 3, 3, 1, rc) == 0);
  assert(rc[0] == 0 && rc[1] == -1 && rc[2] == 0);
  assert(three_batch_io(session, keys, sizes, 0, 1, 0, rc) != 0 && rc[0] == -1);
  assert(three_batch_io(session, keys, sizes, 4, 3, 0, rc) != 0);
  assert(three_batch_io(session, keys, sizes, SIZE_MAX, 3, 0, rc) != 0);
  sizes[2] = 6;
  assert(three_batch_io(session, keys, sizes, 0, 3, 1, rc) != 0);
  sizes[2] = 3;
  assert(three_buffer(session, 5, &base) == 0);
  assert(three_batch_io(session, keys, sizes, 0, 3, 0, rc) != 0);
  three_close(session);
}
