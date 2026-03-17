#!/usr/bin/env python3
"""Quick test: connect and print first few position values."""
import socket
import struct

s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
try:
    s.settimeout(10)
    s.connect(("127.0.0.1", 5555))
    print("Connected")
    STATE, PIXEL = 80, 84 * 84 * 3
    TOTAL = STATE + PIXEL
    data = b""
    while len(data) < TOTAL:
        data += s.recv(TOTAL - len(data))
    st = struct.unpack("<3f3ffiihhhhhh5fIIBB2x", data[:80])
    print(f"First state: pos=({st[0]:.1f}, {st[1]:.1f}, {st[2]:.1f}) level={st[12]}")
    # Send CMD_RESET, then get a few more states
    s.sendall(struct.pack("B", 0x04))  # CMD_RESET
    for i in range(10):
        data = b""
        while len(data) < TOTAL:
            data += s.recv(TOTAL - len(data))
        s.sendall(struct.pack("<BbbH", 0x01, 0, 0, 0))  # CMD_ACTION
        st = struct.unpack("<3f3ffiihhhhhh5fIIBB2x", data[:80])
        print(f"  Frame {i+1}: pos=({st[0]:.1f}, {st[1]:.1f}, {st[2]:.1f}) level={st[12]}")
    s.close()
    print("OK")
except Exception as e:
    print("Error:", e)
