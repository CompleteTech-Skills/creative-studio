# Camera support rigs

`scripts/camera3d_rigs.py` turns the physical settings of a camera support into
exact camera transforms. It needs the optional rig environment
(`requirements-rig.txt`) and calculates motion only: it renders nothing, detects
no collisions and does not judge the shot.

| Function | Support | Main settings |
| --- | --- | --- |
| `dolly_track` | Dolly on a smooth rail at constant speed | Rail points, open or closed, elevation, bank |
| `jib_crane` | Rigid boom on a pedestal with a self-leveling head | Base, pedestal height, arm length, boom pitch, swing, pan and tilt |
| `steadicam_follow` | Critically damped spring and damper behind a subject | Subject positions, offset, natural frequencies |
| `handheld_imu` | Seeded breathing and tremor over another sequence | Seed, amplitudes, frequencies |

```python
from camera3d_rigs import animation_tracks, handheld_imu, jib_crane

fps = {'numerator': 24, 'denominator': 1}
rise = [{'time': {'frame': 0}, 'value': -0.2, 'interpolation': 'hermite', 'out_tangent': 0},
        {'time': {'frame': 96}, 'value': 0.9, 'in_tangent': 0}]
shot = jib_crane(duration_frames=96, fps=fps, base_m=[0, 0, 6], pedestal_height_m=1.2,
                 arm_length_m=3.5, boom_pitch_rad=rise, aim_m=[0, 1, 0])
tracks = animation_tracks(handheld_imu(shot, seed=7), 'main')
```

## Output

Every function returns `{fps, duration_frames, samples}`. `samples` holds one
`{time, transform}` for each frame and one for the terminal boundary, so a shot of
96 frames has 97. Each `transform` is a canonical Camera3D transform: meters,
XYZW quaternion, unit scale, right-handed Y-up, viewing along local -Z. Motion is
baked, so frames can be read in any order.

`animation_tracks(sequence, camera_id)` returns validated world-space Animation3D
translation and rotation tracks. Validation takes about 0.4 ms a frame.

## Behavior

- **Rail:** a centripetal Catmull-Rom curve through every point. Equal times
  cover equal rail lengths. A rail that doubles straight back is refused.
  Elevation and bank are one number or one per rail point, eased between points.
- **Jib:** the camera stays exactly `arm_length_m` from the top of the pedestal.
  At zero angles the arm points along -Z. Positive pitch raises it; positive
  yaw swings it left. Angles and height take a number or Animation3D float keys
  (`step`, `linear` or `hermite`).
- **Steadicam:** the camera starts at rest and never overshoots its subject. It
  trails a subject at constant speed by `1 / (pi * frequency_hz)` seconds.
- **Handheld:** changes rotation only. A seed gives the same curves in seconds at
  any frame rate. Repeated runs are identical on one machine; another NumPy build
  can differ in the last digits. Peak frequency is 1.25 times the setting and must
  stay below half the frame rate.
- **Horizon:** the dolly (without bank), jib and Steadicam keep it level. A view
  straight up or down has no level horizon and is refused. Handheld adds roll.
- **Limits:** 100,000 frames, 4,096 rail points, 4,096 keys per setting, and input
  positions within 1,000 km of the origin. Bad input raises `RigError`.

## Dolly zoom

To hold a subject's height while the dolly moves, set
`focal_length_mm = sensor_height_mm * distance / framed_height`, where both lengths
are in meters, with `sensor_fit` set to `vertical`. With a horizontal fit, the
raster aspect changes the framed height. The test suite checks this pairing from
0.7 m to 2.8 m through the reference projection.
