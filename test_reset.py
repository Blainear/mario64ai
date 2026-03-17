from vec_single_process import VecSingleProcess
print('Creating vec env...')
vec = VecSingleProcess(n_envs=1)
print('Env created, resetting...')
obs = vec.reset_all()
print(f'Reset done, obs type: {type(obs)}')
print(f'First obs: {obs[0]}')
vec.close()
print('Done')
