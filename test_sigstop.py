"""Test if SIGSTOP/SIGCONT causes progressive slowdown with SM64."""
import time
import os
import signal
import sys
sys.path.insert(0, os.path.dirname(__file__))

from sm64_rl_env import SM64RLEnv

# Temporarily disable the env's internal pause/resume
orig_pause = SM64RLEnv._pause_game
orig_resume = SM64RLEnv._resume_game
SM64RLEnv._pause_game = lambda self: None
SM64RLEnv._resume_game = lambda self: None

env = SM64RLEnv(port=7654, max_steps=1500, display=":100")
obs, info = env.reset()
pid = env.process.pid
print(f"Reset done. SM64 pid={pid}")

def run_test(name, n_steps, use_sigstop):
    times = []
    for i in range(n_steps):
        if use_sigstop:
            os.kill(pid, signal.SIGCONT)
            time.sleep(0.001)  # let SM64 wake up
        
        t0 = time.perf_counter()
        action = env.action_space.sample()
        obs2, reward, done, trunc, info2 = env.step(action)
        t1 = time.perf_counter()
        
        if use_sigstop:
            os.kill(pid, signal.SIGSTOP)
        
        dt = (t1 - t0) * 1000
        times.append(dt)
        if done or trunc:
            if use_sigstop:
                os.kill(pid, signal.SIGCONT)
            obs2, info2 = env.reset()
            if use_sigstop:
                os.kill(pid, signal.SIGSTOP)
    
    print(f"\n=== {name} ({n_steps} steps) ===")
    for chunk_start in range(0, n_steps, 100):
        chunk = times[chunk_start:chunk_start+100]
        if chunk:
            print(f"  Steps {chunk_start}-{chunk_start+len(chunk)-1}: "
                  f"avg={sum(chunk)/len(chunk):.1f}ms "
                  f"min={min(chunk):.1f}ms max={max(chunk):.1f}ms")
    avg_all = sum(times) / len(times)
    print(f"  Overall: avg={avg_all:.1f}ms, FPS={1000/avg_all:.0f}")

# Test 1: No SIGSTOP
run_test("Without SIGSTOP", 500, False)

# SIGSTOP to prepare for test 2
os.kill(pid, signal.SIGSTOP)
time.sleep(0.5)

# Test 2: With SIGSTOP
run_test("With SIGSTOP", 500, True)

# Cleanup
try:
    os.kill(pid, signal.SIGCONT)
except:
    pass
env.close()
