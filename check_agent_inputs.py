import json
with open("agent_inputs.json") as f:
    frames = json.load(f)
print("Total frames:", len(frames))
print("First 10:")
for i, fr in enumerate(frames[:10]):
    print(f"  {i}: stick=({fr['stick_x']},{fr['stick_y']}) btn=0x{fr['buttons']:04x}")
print("Unique buttons:", set(fr["buttons"] for fr in frames))
nonzero = sum(1 for fr in frames if fr["stick_x"] != 0 or fr["stick_y"] != 0 or fr["buttons"] != 0)
print(f"Non-zero inputs: {nonzero}/{len(frames)}")
