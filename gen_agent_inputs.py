#!/usr/bin/env python3
import json, struct

with open("agent_inputs.json") as f:
    frames = json.load(f)

with open("agent_inputs_only.bin", "wb") as f:
    for fr in frames:
        sx = max(-128, min(127, int(fr["stick_x"])))
        sy = max(-128, min(127, int(fr["stick_y"])))
        btn = int(fr["buttons"])
        f.write(struct.pack("<bbH", sx, sy, btn))

print(f"Wrote {len(frames)} frames to agent_inputs_only.bin")
