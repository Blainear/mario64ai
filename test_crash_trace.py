"""Run SM64 with stderr redirected to a file to catch crash backtrace."""
import time, os, subprocess, socket, struct, random

SM64_PATH = os.path.expanduser("~/mario64ai/build/us_pc/sm64.us")
PORT = 7654
DISPLAY = ":100"
CRASH_LOG = os.path.expanduser("~/mario64ai/crash.log")

A_BUTTON = 0x8000
START_BUTTON = 0x1000
CMD_ACTION = 0x01
CMD_RESET = 0x04

STICK_DIRS = [(0, 0), (0, 127), (0, -127), (127, 0), (-127, 0),
              (90, 90), (90, -90), (-90, 90), (-90, -90)]
BUTTON_COMBOS = [0, A_BUTTON, 0x4000, 0x2000, A_BUTTON | 0x2000]
NUM_ACTIONS = len(STICK_DIRS) * len(BUTTON_COMBOS)

STATE_SIZE = 80
FRAME_SIZE = 84 * 84 * 3
RECV_SIZE = STATE_SIZE + FRAME_SIZE

def send_action(sock, sx, sy, btn):
    sock.sendall(struct.pack('<B', CMD_ACTION) + struct.pack('<bbH', sx, sy, btn))

def recv_state(sock):
    data = b''
    while len(data) < RECV_SIZE:
        chunk = sock.recv(RECV_SIZE - len(data))
        if not chunk:
            raise ConnectionError("SM64 disconnected")
        data += chunk
    vals = struct.unpack_from('<3f3ffi2h2h2hfffffIIBB2x', data[:STATE_SIZE])
    return {"level": vals[12], "health": vals[8], "pos": vals[0:3]}

def send_reset(sock):
    sock.sendall(struct.pack('<B', CMD_RESET))

crash_log = open(CRASH_LOG, "w")
print(f"Crash log: {CRASH_LOG}")

env = os.environ.copy()
env["SM64_RL_PORT"] = str(PORT)
env["DISPLAY"] = DISPLAY

proc = subprocess.Popen([SM64_PATH], cwd=os.path.dirname(SM64_PATH),
                        env=env, stdout=subprocess.DEVNULL, stderr=crash_log)

time.sleep(0.5)
sock = None
for attempt in range(30):
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.connect(("127.0.0.1", PORT))
        break
    except ConnectionRefusedError:
        sock.close()
        sock = None
        time.sleep(0.1)

if not sock:
    print("Failed to connect")
    proc.kill()
    crash_log.close()
    exit(1)

print("Connected. Navigating menus...")
for i in range(1500):
    state = recv_state(sock)
    btn = 0
    cycle = i % 120
    if cycle == 0: btn = START_BUTTON
    elif cycle == 40: btn = A_BUTTON
    elif cycle == 80: btn = A_BUTTON
    send_action(sock, 0, 0, btn)
    if state["level"] > 3 and state["health"] > 0:
        break

print(f"In level {state['level']}. Sending reset to BoB...")
send_reset(sock)
for i in range(300):
    state = recv_state(sock)
    send_action(sock, 0, 0, 0)
    if state["level"] == 9 and state["pos"][1] > 0:
        break

print(f"In BoB. Running 100 random steps...")
for step in range(100):
    action = random.randint(0, NUM_ACTIONS - 1)
    si = action % len(STICK_DIRS)
    bi = action // len(STICK_DIRS)
    sx, sy = STICK_DIRS[si]
    btn = BUTTON_COMBOS[bi]
    send_action(sock, sx, sy, btn)
    state = recv_state(sock)

print("Now sending reset + random actions to trigger crash...")
send_reset(sock)
for i in range(200):
    state = recv_state(sock)
    send_action(sock, 0, 0, 0)
    if state["level"] == 9 and state["health"] >= 0x0800:
        break
print(f"Warp done in {i+1} frames. Running random actions...")

try:
    for step in range(500):
        action = random.randint(0, NUM_ACTIONS - 1)
        si = action % len(STICK_DIRS)
        bi = action // len(STICK_DIRS)
        sx, sy = STICK_DIRS[si]
        btn = BUTTON_COMBOS[bi]
        send_action(sock, sx, sy, btn)
        state = recv_state(sock)
    print(f"500 steps completed without crash!")
except (ConnectionError, ConnectionResetError, BrokenPipeError, OSError) as e:
    print(f"CRASH at step {step}: {e}")

sock.close()
time.sleep(0.5)
proc.wait(timeout=2)
crash_log.close()

print(f"\nCrash log contents:")
with open(CRASH_LOG) as f:
    print(f.read())
