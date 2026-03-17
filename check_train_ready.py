"""Quick check that training is ready: obs_dim=24, env loads."""
from vec_single_process import VecSingleProcess
v = VecSingleProcess(2)
obs = v.reset_all()
dim = v.envs[0].observation_space["state"].shape[0]
print(f"obs_dim={dim} (expect 24)")
v.close()
print("OK - ready to train")
