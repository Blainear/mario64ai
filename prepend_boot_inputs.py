"""Prepend menu navigation inputs so the game can reach BoB before agent inputs.
The rendered build starts at title; we need ~400 frames to get past intro + menus.
Uses START+A pulses (like headless init) - may need tuning per build."""
import struct
import os

BOOT_NEUTRAL = 200   # frames of neutral for intro
BOOT_START_A = 250  # frames of START+A pulses to navigate menus
START_A = 0x8000 | 0x1000  # A_BUTTON | START_BUTTON

def main():
    base = os.path.dirname(os.path.abspath(__file__))
    
    with open(os.path.join(base, 'inputs.bin'), 'rb') as f:
        agent_data = f.read()
    
    n_agent = len(agent_data) // 4
    boot = []
    # Neutral
    for _ in range(BOOT_NEUTRAL):
        boot.append(struct.pack('bbH', 0, 0, 0))
    # START+A pulses (every 5 frames, like headless)
    for i in range(BOOT_START_A):
        if i % 15 < 3:
            boot.append(struct.pack('bbH', 0, 0, START_A))
        else:
            boot.append(struct.pack('bbH', 0, 0, 0))
    
    with open(os.path.join(base, 'inputs_with_boot.bin'), 'wb') as f:
        f.write(b''.join(boot))
        f.write(agent_data)
    
    total = BOOT_NEUTRAL + BOOT_START_A + n_agent
    print(f'Prepend: {BOOT_NEUTRAL} neutral + {BOOT_START_A} START+A = {BOOT_NEUTRAL + BOOT_START_A} boot frames')
    print(f'Total: {total} frames ({total * 4} bytes) -> {os.path.join(base, "inputs_with_boot.bin")}')

if __name__ == '__main__':
    main()
