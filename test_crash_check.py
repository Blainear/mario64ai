"""Check if SM64 process actually crashes (SIGSEGV) or just disconnects."""
import time, os, subprocess, sys
sys.path.insert(0, os.path.expanduser("~/mario64ai"))
from sm64_rl_env import SM64RLEnv

env = SM64RLEnv(port=7654, max_steps=300, display=':100')

try:
    obs, info = env.reset()
    print(f"Boot OK. PID={env.process.pid}", flush=True)

    for step in range(100):
        obs, r, term, trunc, info = env.step(env.action_space.sample())

    print(f"100 random steps done. Sending reset...", flush=True)
    obs, info = env.reset()
    print(f"Reset done. Running random actions until crash...", flush=True)

    pid = env.process.pid
    for step in range(500):
        obs, r, term, trunc, info = env.step(env.action_space.sample())

        if info.get("dead") and r == -20.0 and env.sock is None:
            print(f"CRASH detected at step {step}!", flush=True)
            time.sleep(0.2)
            poll = env.process.poll()
            print(f"  Process PID={pid} poll result: {poll}", flush=True)
            if poll is not None:
                print(f"  Process EXITED with code {poll} (signal = {-poll if poll < 0 else 'N/A'})", flush=True)
            else:
                print(f"  Process is STILL RUNNING (socket error, not segfault)", flush=True)
            
            crash_log = os.path.expanduser(f"~/mario64ai/crash_{env.port}.log")
            if os.path.exists(crash_log):
                with open(crash_log) as f:
                    content = f.read()
                if "=== CRASH" in content:
                    print(f"  CRASH BACKTRACE FOUND:")
                    for line in content.split('\n'):
                        if 'CRASH' in line or '(' in line:
                            print(f"    {line}")
                else:
                    print(f"  No crash backtrace in log (last 3 lines):")
                    for line in content.strip().split('\n')[-3:]:
                        print(f"    {line}")
            break

        if term or trunc:
            obs, info = env.reset()
            pid = env.process.pid

    else:
        print(f"500 steps completed without crash!")

except Exception as e:
    print(f"Error: {e}")
    import traceback; traceback.print_exc()
finally:
    env.close()
