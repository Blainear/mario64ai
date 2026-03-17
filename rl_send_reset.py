import socket, struct

sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.connect(("127.0.0.1", 5555))
print("Connected")

# Read first frame to unblock
data = sock.recv(21248)
print(f"Got {len(data)} bytes")

# Send reset
sock.sendall(struct.pack("B", 0x04))
print("Reset sent")
sock.close()
