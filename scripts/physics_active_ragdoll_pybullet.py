"""The same active ragdoll on Bullet's jointed bodies, with a torque motor at every joint.

Imported, this file starts one worker; it needs no PyBullet itself. The worker is a private copy
of this file run with Python -I in the interpreter that has PyBullet, as physics_pybullet_worker
is, so nothing beside it or on PYTHONPATH can be loaded in its place.
"""
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile

MAX_TICKS = 400_000
MAX_JOB_BYTES = 512 * 1024 * 1024
# A motor holds its torque for one tick, so a tick must be short beside the joint's response.
TICK_SHARE = .25
LIMIT_TOLERANCE_RAD = 1e-4


class Motors:
    """Runs one tree of bones at a time in the optional PyBullet interpreter."""

    def __init__(self, interpreter=None):
        from physics_backends import BackendError, PyBulletBackend
        self.backend = PyBulletBackend(interpreter)
        try:
            self.backend._discover()
        except (BackendError, OSError, ValueError) as exc:  # Their messages can hold a local path.
            self._busy(exc)
            self._fail('RAGDOLL_PYBULLET', 'PyBullet 3.2.7 is not available in this interpreter.',
                       'Install requirements-physics-pybullet.txt in a separate Python 3.11 environment.')

    @staticmethod
    def _fail(code, message, correction='Use the numpy solver for this bake.', **details):
        from physics_active_ragdoll import STAGE
        from rig_errors import RigError
        raise RigError(code, message, stage=STAGE, correction=correction, **details) from None

    def _busy(self, exc):
        if getattr(exc, 'report', {}).get('code') == 'PHYSICS_BUSY':
            self._fail('RAGDOLL_PYBULLET_BUSY', 'Another physics worker is running.', 'Try again when it ends.')

    def solve(self, tree, stride):
        import numpy as np
        from physics_backends import BackendError, _run_process
        from rig_math import qangle, qinverse, qmul
        if np.ptp(tree.offsets, axis=0).max() > 1e-6 or np.ptp(tree.rods, axis=0).max() > 1e-6:
            self._fail('RAGDOLL_PYBULLET_SHAPE', 'The clip moves or scales a listed bone along its parent.')
        rods = np.linalg.norm(tree.rods[0], axis=1)
        along = tree.mass_kg * tree.radius_m**2 / 2
        across = along / 2 + tree.mass_kg * rods**2 / 12
        smallest = np.minimum(along, across)
        fastest = max(float(np.max(tree.kd / smallest)), float(np.sqrt(np.max(tree.kp / smallest))))
        ticks = max(1, math.ceil(float(np.max(tree.steps)) * fastest / TICK_SHARE))
        if ticks * len(tree.steps) > MAX_TICKS:
            self._fail('RAGDOLL_PYBULLET_STEP', 'The PyBullet motors would need too many steps for these gains.',
                       expected=MAX_TICKS, observed=ticks * len(tree.steps))
        job = {name: getattr(tree, name).tolist() for name in
               ('parents', 'kp', 'kd', 'max_torque_nm', 'mass_kg', 'gravity', 'steps', 'targets', 'anchor', 'origin')}
        job.update(offsets=tree.offsets[0].tolist(), rods=tree.rods[0].tolist(), inertia=np.stack(
            [across, along, across], axis=1).tolist(), ticks=ticks, stride=stride, impulses=[
            dict(step=step, bone=bone, along=part, impulse=impulse.tolist())
            for step, items in tree.impulses.items() for bone, part, impulse in items])
        with tempfile.TemporaryDirectory(prefix='hatch-ragdoll-') as directory:
            root = Path(directory)
            (root / 'worker.py').write_bytes(Path(__file__).read_bytes())
            payload = json.dumps(job, allow_nan=False).encode()
            (root / 'worker-job.json').write_bytes(payload)
            try:
                _run_process([self.backend.executable, '-I', str(root / 'worker.py'), str(root / 'worker-job.json'),
                              hashlib.sha256(payload).hexdigest()], root, timeout=600, memory_bytes=4 * 1024**3,
                             output_bytes=2 * MAX_JOB_BYTES)
                answer = json.loads((root / 'states.json').read_bytes())
                states = np.array(answer['rotations'], dtype=float)
                if states.shape != ((len(tree.steps)) // stride + 1, len(tree.names), 4) or not np.isfinite(states).all():
                    raise ValueError('Unexpected worker states.')
                largest, limited = float(answer['max_torque_nm']), int(answer['limited'])
            except (BackendError, OSError, ValueError, KeyError, TypeError) as exc:
                self._busy(exc)
                self._fail('RAGDOLL_PYBULLET_FAILED', 'The PyBullet worker did not finish this bake.')
        # The motors do not know the rig's joint limits, so a motion that reaches one is not kept.
        for index in range(len(tree.names)):
            for before, state in zip(tree.anchor[::stride], states) if tree.limits[index] else ():
                parent = state[tree.parents[index]] if index else before
                local = qmul(qinverse(parent), state[index])
                if qangle(local, tree.limit(index, local)) > LIMIT_TOLERANCE_RAD:
                    self._fail('RAGDOLL_PYBULLET_LIMIT', 'This motion reaches a joint limit, which the motors do not have.')
        return states, largest, limited


def main():
    import numpy as np
    import pybullet as p
    path = Path(sys.argv[1])
    if path.is_symlink() or path.stat().st_size > MAX_JOB_BYTES:
        raise ValueError('Invalid job.')
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != sys.argv[2]:
        raise ValueError('The job changed.')
    job = json.loads(payload)

    def multiply(left, right):
        x, y, z, w = left
        a, b, c, d = right
        return np.array([w*a + x*d + y*c - z*b, w*b - x*c + y*d + z*a, w*c + x*b - y*a + z*d, w*d - x*a - y*b - z*c])

    def inverse(value):
        return np.array([-value[0], -value[1], -value[2], value[3]])

    def turn(vector):
        angle = math.sqrt(vector @ vector)
        return np.append(vector * (math.sin(angle / 2) / angle if angle > 1e-12 else .5), math.cos(angle / 2))

    def vector(value):
        value = -value if value[3] < 0 else value
        sine = math.sqrt(value[:3] @ value[:3])
        return value[:3] * (2 * math.atan2(sine, value[3]) / sine if sine > 1e-12 else 2.)

    def rotate(value, point):
        return multiply(multiply(value, np.append(point, 0.)), inverse(value))[:3]

    parents, count = job['parents'], len(job['parents'])
    targets, anchor, origin = (np.array(job[name]) for name in ('targets', 'anchor', 'origin'))
    kp, kd, limit, rods = (np.array(job[name]) for name in ('kp', 'kd', 'max_torque_nm', 'rods'))
    gravity, impulses = np.array(job['gravity']), {}
    for item in job['impulses']:
        impulses.setdefault(item['step'], []).append(item)

    def frame(rod):
        """Rotation that puts the Y axis, the long axis of the inertia, along the rod."""
        rod = rod / math.sqrt(rod @ rod)
        if rod[1] < -.999999:
            return np.array([1., 0., 0., 0.])
        value = np.array([rod[2], 0., -rod[0], 1 + rod[1]])
        return value / math.sqrt(value @ value)

    client = p.connect(p.DIRECT)
    if client < 0:
        raise RuntimeError('PyBullet DIRECT connection failed.')
    try:
        # The fixed base moves with the head of the first bone but does not turn. Its motion acts
        # on the limbs as extra gravity, and its turning only moves the pose the first motor wants.
        inertial = [frame(rod) for rod in rods]
        body = p.createMultiBody(
            baseMass=0, linkMasses=job['mass_kg'], linkCollisionShapeIndices=[-1] * count,
            linkVisualShapeIndices=[-1] * count, linkPositions=job['offsets'], linkOrientations=[[0, 0, 0, 1]] * count,
            linkInertialFramePositions=(rods / 2).tolist(), linkInertialFrameOrientations=[v.tolist() for v in inertial],
            linkParentIndices=[parent + 1 for parent in parents], linkJointTypes=[p.JOINT_SPHERICAL] * count,
            linkJointAxis=[[0, 0, 1]] * count, physicsClientId=client)
        for index in range(-1, count):
            p.changeDynamics(body, index, linearDamping=0, angularDamping=0, jointDamping=0, maxJointVelocity=1e6,
                             physicsClientId=client)
        for index in range(count):
            p.changeDynamics(body, index, localInertiaDiagonal=job['inertia'][index], physicsClientId=client)
            # Switch off the default velocity motor; only the torques below act.
            p.setJointMotorControlMultiDof(body, index, p.POSITION_CONTROL, targetPosition=[0, 0, 0, 1],
                                           positionGain=0, velocityGain=0, force=[0, 0, 0], physicsClientId=client)

        def wanted(step):
            return [vector(multiply(targets[step + 1, index], inverse(targets[step, index]))) / job['steps'][step]
                    for index in range(count)]

        def state():
            links = p.getLinkStates(body, list(range(count)), computeLinkVelocity=1, computeForwardKinematics=1,
                                    physicsClientId=client)
            return [np.array(link[5]) for link in links], [np.array(link[7]) for link in links]

        turning = vector(multiply(anchor[1], inverse(anchor[0]))) / job['steps'][0]
        for index, speed in enumerate(wanted(0)):
            pose = targets[0, index]
            if index == 0:
                speed, pose = turning + rotate(anchor[0], speed), multiply(anchor[0], pose)
            p.resetJointStateMultiDof(body, index, pose.tolist(), rotate(inverse(pose), speed).tolist(),
                                      physicsClientId=client)
        rotations, _ = state()
        result, largest, limited, before = [[value.tolist() for value in rotations]], 0., 0, None
        for step, interval in enumerate(job['steps']):
            moving = (origin[step + 1] - origin[step]) / interval
            before = moving if before is None else before
            pull, before = gravity - (moving - before) / interval, moving
            p.setGravity(*pull, physicsClientId=client)
            tick = interval / job['ticks']
            p.setTimeStep(tick, physicsClientId=client)
            turning, change = vector(multiply(anchor[step + 1], inverse(anchor[step]))) / interval, wanted(step)
            over = False
            for number in range(job['ticks']):
                part = number * tick
                rotations, speeds = state()
                base = multiply(turn(turning * part), anchor[step])
                for index, parent in enumerate(parents):
                    joint, carrier = (rotations[parent], speeds[parent]) if parent >= 0 else (base, turning)
                    target = multiply(joint, multiply(turn(change[index] * part), targets[step, index]))
                    torque = (kp[index] * vector(multiply(target, inverse(rotations[index])))
                              + kd[index] * (carrier + rotate(joint, change[index]) - speeds[index]))
                    size = math.sqrt(torque @ torque)
                    if size > limit[index]:
                        torque, size, over = torque * (limit[index] / size), limit[index], True
                    largest = max(largest, size)
                    p.setJointMotorControlMultiDof(body, index, p.TORQUE_CONTROL, physicsClientId=client,
                                                   force=rotate(inverse(rotations[index]), torque).tolist())
                for item in impulses.get(step, ()) if number == 0 else ():
                    # In the frame of the bone's center of mass, which Bullet reads without rounding a world point.
                    index = item['bone']
                    center = multiply(rotations[index], inertial[index])
                    p.applyExternalForce(body, index, rotate(inverse(center), np.array(item['impulse']) / tick).tolist(),
                                         rotate(inverse(inertial[index]), (item['along'] - .5) * rods[index]).tolist(),
                                         p.LINK_FRAME, physicsClientId=client)
                p.stepSimulation(physicsClientId=client)
            limited += over
            if (step + 1) % job['stride'] == 0:
                result.append([value.tolist() for value in state()[0]])
    finally:
        p.disconnect(physicsClientId=client)
    path.with_name('states.json').write_text(json.dumps(
        dict(rotations=result, max_torque_nm=largest, limited=limited), allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
