import numpy as np
data = np.load('tas_data/tas_logit_prior.npy')
print(f'Shape: {data.shape}, dtype: {data.dtype}')
print(f'Min: {data.min():.3f}, Max: {data.max():.3f}')
print(f'First row: {data[0]}')
