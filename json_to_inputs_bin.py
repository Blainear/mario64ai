import json, struct, os

base = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(base, 'agent_inputs.json')) as f:
    inputs = json.load(f)

with open(os.path.join(base, 'inputs.bin'), 'wb') as f:
    for inp in inputs:
        sx = max(-128, min(127, inp['stick_x']))
        sy = max(-128, min(127, inp['stick_y']))
        btn = inp['buttons']
        f.write(struct.pack('bbH', sx, sy, btn))

print(f'Wrote {len(inputs)} frames to {os.path.join(base, "inputs.bin")} ({len(inputs)*4} bytes)')
