# SPDX-License-Identifier: Apache-2.0
"""Immutable, single-writer blocks for one isolated test run."""

import hashlib
import os
import struct

HEADER = struct.Struct("!8sQI32s32s16s")
MAGIC = b"KV3FSv01"
MAX_BYTES = 512 << 20


def digest(data):
    return hashlib.sha256(data).digest()


def manifest_key(namespace, key):
    if not namespace or not isinstance(key, str) or not key:
        raise ValueError("empty namespace or invalid PoolKey")
    return digest(b"manifest:v1" + digest(namespace.encode()) + key.encode())


def layout_hash(sizes):
    return digest(struct.pack(f"!{len(sizes)}Q", *sizes))


def part_keys(key, generation, count):
    return [digest(b"part:v1" + key + generation + struct.pack("!I", i)) for i in range(count)]


def check(client, keys):
    results = client.check(keys)
    if len(results) != len(keys) or any(n not in (None, HEADER.size) for n in results):
        raise OSError(f"unexpected 3FS manifest sizes {results}")
    return [int(n is not None) for n in results]


def publish(client, key, sizes, data, part_bytes):
    if not 0 < len(data) == sum(sizes) <= MAX_BYTES or not 0 < part_bytes <= 8 << 20:
        raise ValueError("invalid block or part size")
    generation = os.urandom(16)
    checksum = digest(data)
    count = (len(data) + part_bytes - 1) // part_bytes
    keys = part_keys(key, generation, count)
    # Complete each SDK write before making this generation visible to lookup.
    for i, k in enumerate(keys):
        client.write([k], [bytes(data[i * part_bytes : (i + 1) * part_bytes])])
    header = HEADER.pack(MAGIC, len(data), part_bytes, layout_hash(sizes), checksum, generation)
    client.write([key], [header])
    return checksum.hex()


def fetch(client, key, sizes, *, inventory=None):
    [header] = client.read([key], [HEADER.size])
    if header is None or len(header) != HEADER.size:
        raise OSError(f"missing or truncated manifest {key.hex()}")
    magic, n, step, layout, checksum, version = HEADER.unpack(header)
    if (
        magic != MAGIC
        or not 0 < n == sum(sizes) <= MAX_BYTES
        or layout != layout_hash(sizes)
        or not 0 < step <= 8 << 20
    ):
        raise OSError(f"invalid manifest or incompatible KV layout {key.hex()}")
    data = bytearray()
    keys = part_keys(key, version, (n + step - 1) // step)
    for k in keys:
        length = min(n - len(data), step)
        [value] = client.read([k], [length])
        if value is None or len(value) != length:
            raise OSError(f"missing or truncated part {k.hex()}")
        data.extend(value)
    if len(data) != n or digest(data) != checksum:
        raise OSError(f"checksum mismatch {key.hex()}")
    if inventory is not None:
        inventory[key.hex()] = HEADER.size
        for i, k in enumerate(keys):
            inventory[k.hex()] = min(n - i * step, step)
    return data, checksum.hex()
