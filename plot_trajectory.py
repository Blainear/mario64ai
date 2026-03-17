import json, os, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter

_base = os.path.dirname(os.path.abspath(__file__))
_path = os.path.join(_base, 'trajectory_data.json')
if not os.path.exists(_path):
    _path = os.path.join(_base, 'sm64-port', 'trajectory_data.json')
with open(_path) as f:
    frames = json.load(f)

xs = [f['x'] for f in frames]
zs = [f['z'] for f in frames]

fig, ax = plt.subplots(figsize=(10,10))
ax.set_xlim(min(xs)-500, max(xs)+500)
ax.set_ylim(min(zs)-500, max(zs)+500)
ax.set_xlabel('X'); ax.set_ylabel('Z')
ax.set_aspect('equal')
ax.plot(-6558, 6464, 'k*', markersize=15, label='Spawn')

trail, = ax.plot([], [], 'b-', alpha=0.4, linewidth=1)
dot, = ax.plot([], [], 'ro', markersize=8)
title = ax.set_title('')

def update(i):
    trail.set_data(xs[:i+1], zs[:i+1])
    dot.set_data([xs[i]], [zs[i]])
    title.set_text(f'Step {frames[i]["step"]} | Coins {frames[i]["coins"]}')
    return trail, dot, title

anim = FuncAnimation(fig, update, frames=len(frames), interval=33, blit=True)
anim.save(os.path.join(_base, 'mario_agent.mp4'), writer=FFMpegWriter(fps=30))
print('Saved mario_agent.mp4')
