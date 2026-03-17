import socket, struct, time, torch, numpy as np
import torch.nn as nn
from torch.distributions import Categorical

class Agent(nn.Module):
    def __init__(self):
        super().__init__()
        self.critic = nn.Sequential(nn.Linear(20,256), nn.Tanh(), nn.Linear(256,256), nn.Tanh(), nn.Linear(256,1))
        self.actor  = nn.Sequential(nn.Linear(20,256), nn.Tanh(), nn.Linear(256,256), nn.Tanh(), nn.Linear(256,45))
    def get_action(self, obs):
        with torch.no_grad():
            logits = self.actor(obs)
            return Categorical(logits=logits).sample().item()

STICK_DIRS = [(0,0),(0,127),(0,-127),(127,0),(-127,0),(90,90),(-90,90),(90,-90),(-90,-90)]
BUTTON_COMBOS = [0x0000, 0x8000, 0x4000, 0x2000, 0x8020]

agent = Agent()
ckpt = torch.load("train_dir/headless_vec_ppo/checkpoint.pt", map_location="cpu")
agent.load_state_dict(ckpt["model"])
agent.eval()
print("Policy loaded")

sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
print("Waiting for SM64...")
for _ in range(60):
    try:
        sock.connect(("127.0.0.1", 5555))
        break
    except ConnectionRefusedError:
        import time; time.sleep(1)
else:
    print("ERROR: could not connect"); exit(1)
print("Connected to SM64")

STATE_SIZE = 80
PIXEL_SIZE = 84 * 84 * 3
TOTAL = STATE_SIZE + PIXEL_SIZE

def recv_exact(s, n):
    buf = b""
    while len(buf) < n:
        chunk = s.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Server closed")
        buf += chunk
    return buf

# Send reset to warp to BoB
data = recv_exact(sock, TOTAL)
sock.sendall(struct.pack("B", 0x04))
print("Reset sent, waiting for BoB to load...")

# Wait 600 frames for BoB to load, then proceed
for i in range(600):
    data = recv_exact(sock, TOTAL)
    sock.sendall(struct.pack("<BbbH", 0x01, 0, 0, 0))
print("Waited 600 frames, proceeding...")

# Run policy for 1500 frames
print("Running policy...")
act = None
for frame in range(1500):
    data = recv_exact(sock, TOTAL)
    st = struct.unpack("<3f3ffiihhhhhh5fIIBB2x", data[:80])
    pos_x, pos_y, pos_z = st[0], st[1], st[2]
    vel_x, vel_y, vel_z = st[3], st[4], st[5]
    face_yaw = st[6]
    action_val = st[7]
    health = st[8]
    coins = st[9]
    stars = st[10]
    level = st[12]
    dead_byte = st[22]

    obs = np.array([
        pos_x, pos_y, pos_z,
        vel_x, vel_y, vel_z,
        face_yaw, float(health), float(coins), float(stars),
        float(action_val), float(level), float(dead_byte),
        pos_x, pos_z, vel_x, vel_z,
        face_yaw, float(health), float(coins),
    ], dtype=np.float32)

    if frame % 4 == 0:  # new action every 4 frames
        obs_t = torch.tensor(obs).unsqueeze(0)
        act = agent.get_action(obs_t)
    stick_x, stick_y = STICK_DIRS[act % 9]
    buttons = BUTTON_COMBOS[act // 9]

    sock.sendall(struct.pack("<BbbH", 0x01, stick_x, stick_y, buttons))

    if frame % 100 == 0:
        print(f"Frame {frame}: pos=({pos_x:.0f},{pos_y:.0f},{pos_z:.0f}) coins={coins} level={level}")

# Send neutral for a bit then disconnect
for _ in range(60):
    try:
        data = recv_exact(sock, TOTAL)
        sock.sendall(struct.pack("<BbbH", 0x01, 0, 0, 0))
    except:
        break

sock.close()
print("Done!")
