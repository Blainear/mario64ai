import subprocess, os, time, socket

os.system('pkill -f sm64.us 2>/dev/null; pkill -f Xvfb 2>/dev/null')
time.sleep(1)

subprocess.Popen(['Xvfb', ':100', '-screen', '0', '320x240x24', '-ac', '+extension', 'GLX'],
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(2)

env = os.environ.copy()
env['DISPLAY'] = ':100'
env['SM64_RL_PORT'] = '7654'
sm64 = subprocess.Popen(['./build/us_pc/sm64.us'], env=env,
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
time.sleep(4)

# Read any output
import select
output = b''
while select.select([sm64.stdout], [], [], 0.1)[0]:
    output += sm64.stdout.read1(4096)
print('SM64 startup output:')
print(output.decode(errors='replace')[:2000])

# Try connecting
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
try:
    s.connect(('127.0.0.1', 7654))
    print('Connected OK')
    s.close()
except Exception as e:
    print(f'Connection failed: {e}')

sm64.terminate()
