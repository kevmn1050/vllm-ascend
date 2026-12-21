#!/usr/bin/env bash
# Run in the same Linux environment and with the same C++ ABI as KvCacheLib.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
src=${HF3FS_SRC:-/work/3FS-1ef19c8}
sdk=${1:-${HF3FS_SDK_DIR:-$src/build/vllm-1ef19c8/sdk}}
cxx=${CXX:-clang++-18}
if [[ -z ${CXX:-} ]] && ! command -v "$cxx" >/dev/null; then cxx=c++; fi

if [[ $(uname -s) != Linux || ! -f $sdk/include/KvCacheLib.h || ! -f $sdk/lib/libhf3fs_kvcache.so ]]; then
    printf 'Expected a Linux SDK in %s. Run the pinned 3FS SDK build first.\n' "$sdk" >&2
    exit 1
fi
sdk=$(cd -- "$sdk" && pwd -P)
out=${HF3FS_BRIDGE_OUT:-$sdk/lib}
mkdir -p -- "$out"
out=$(cd -- "$out" && pwd -P)
tmp=$(mktemp "$out/.libhf3fs_bridge.so.XXXXXX")
trap 'rm -f -- "$tmp"' EXIT
"$cxx" -std=c++20 -O2 -Wall -Wextra -fPIC -fvisibility=hidden -shared -pthread \
    -isystem "$sdk/include" "$here/bridge.cc" -L"$sdk/lib" -lhf3fs_kvcache \
    -Wl,-z,defs -Wl,-rpath,"\$ORIGIN" -Wl,-rpath,"$sdk/lib" -o "$tmp"

# Catch missing transitive libraries, ABI mismatches and missing symbols now.
deps=$(ldd "$tmp")
preload=
if [[ "$deps" == *libjemalloc.so.2* ]]; then
    # The upstream build enables initial-exec TLS. Late dlopen can exhaust glibc static TLS.
    preload="$sdk/lib/libjemalloc.so.2"
    [[ -r "$preload" ]] || { echo "Missing $preload" >&2; exit 1; }
fi
LD_PRELOAD="$preload" "${PYTHON:-python3}" - "$tmp" <<'PY'
import ctypes, sys
lib = ctypes.CDLL(sys.argv[1])
for op in ("open", "io", "close"):
    getattr(lib, "hf3fs_bridge_" + op)
PY
chmod 755 "$tmp"
mv -f -- "$tmp" "$out/libhf3fs_bridge.so"
printf 'Bridge ready: %s/libhf3fs_bridge.so\nSDK: %s\n' "$out" "$sdk"
