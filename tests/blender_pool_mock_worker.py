"""Stand-in worker for the pool tests: the real protocol loop with scripted scene commands."""
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
import time
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from blender_worker_pool import PROTOCOL, serve

MODE = sys.argv[1]
replies = sys.stdout.buffer
loads = 0


def png(path, width, height):
    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))
    rows = (b'\0' + b'\x10\x20\x30\xff' * width) * height
    Path(path).write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 6, 0, 0, 0))
                           + chunk(b'tEXt', b'File\0' + str(path).encode()) + chunk(b'IDAT', zlib.compress(rows)) + chunk(b'IEND', b''))


def load_scene(path):
    global loads
    loads += 1
    if Path(path).read_bytes() == b'broken':
        raise ValueError('not a blend file')
    if Path(path).read_bytes() == b'touch':
        Path(path).write_bytes(b'changed')
    return {}


def render_frame(output, frame, width=8, height=4, samples=1, camera=None):
    if camera == 'no-file':
        return {}
    if camera == 'not-a-png':
        Path(output).write_bytes(b'nonsense' * 100)
        return {}
    if camera == 'link':
        os.symlink('/etc/hostname', output)
        return {}
    png(output, width, height)
    return dict(frame=frame, pid=os.getpid(), loads=loads, directory=str(Path(output).parent))


def eval_geonodes(object, frame):
    """The object name selects a failure; anything else reports what the worker sees."""
    if object == 'error':
        raise RuntimeError('x' * 100000)
    if object == 'crash':
        print('native crash text', file=sys.stderr, flush=True)
        os.kill(os.getpid(), signal.SIGSEGV)
    if object == 'hang':
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
        Path(os.environ['LANG']).write_text(str(child.pid))
        time.sleep(60)
    if object == 'grow':
        hoard = []
        while True:
            hoard.append(bytearray(os.urandom(1024 * 1024)) * 8)
            time.sleep(.005)
    if object == 'keep':
        globals()['kept'] = bytearray(b'x' * (160 * 1024 * 1024))
    if object == 'noise':
        replies.write(b'Fra:1 Mem:12M\n')
    if object == 'flood':
        replies.write(b'x' * 200000)
    if object == 'deep':
        replies.write(b'[' * 5000 + b'\n')
    if object == 'wrong-id':
        replies.write(b'{"id":999,"ok":true,"result":{}}\n')
    if object == 'extra':
        replies.write(b'{"id":%d,"ok":true,"result":{}}\n' % frame)
    if object == 'log':
        for _ in range(40):
            os.write(2, b'y' * 1024 * 1024)
            time.sleep(.02)
    if object == 'slow':
        time.sleep(.3)
    return dict(pid=os.getpid(), loads=loads, environment=sorted(os.environ), log=os.fstat(2).st_size)


if __name__ == '__main__':
    nonce = sys.argv[-1]
    print('Blender 4.5.3 LTS (mock banner)')
    print('{"ready":"someone else"}')
    if MODE == 'silent':
        time.sleep(60)
    if MODE == 'exit':
        sys.exit('mock refuses to start')
    if MODE == 'chatty':
        print('z' * 200000)
    print('partial line', end='', flush=True)
    serve(sys.stdin.buffer, replies, dict(load_scene=load_scene, render_frame=render_frame, eval_geonodes=eval_geonodes),
          dict(ready=nonce, protocol=2 if MODE == 'future' else PROTOCOL, version='mock'))
    if MODE == 'stubborn':
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        time.sleep(60)
