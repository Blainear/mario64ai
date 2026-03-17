from vec_single_process import VecSingleProcess
vec = VecSingleProcess(n_envs=1)
obs = vec.reset_all()
print('Reset OK')
for i in range(100):
    results = vec.step_all([0])
    obs, reward, term, trunc, info = results[0]
print(f'100 steps OK, pos={info.get("pos","?")}')
vec.close()
