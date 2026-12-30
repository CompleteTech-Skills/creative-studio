# Offline lighting rig meter

`scripts/lookdev_rig_meter.py` estimates direct incident illuminance from a pinned
`lighting-rig3d` document. It resolves the rig and each light through
`lookdev_contracts.Registry`, so the exact resource references and source hashes
are checked before any value is reported. This is an analytical meter; it does
not render a scene or establish rendered illumination.

## Coordinates and units

Supply the measured point in world-space meters and a nonzero world-space
surface normal. The normal is normalized by the meter. A light on the wrong
side of the surface contributes zero; incidence is multiplied by the positive
cosine between the normal and the direction toward the light.

Light orientation is the contract's unit quaternion in XYZW order. Point lights
do not use orientation. The meter treats local -Z as the emitted direction for
spot and directional lights; for a directional light the toward-source vector
is the opposite, local +Z direction after rotation.
Spot inner and outer angles are half-angles in radians. The spot has full
strength within the inner cone, zero strength beyond the outer cone, and linear
attenuation between them.

| Light type | Contract intensity | Meter behavior |
| --- | --- | --- |
| `point` | candela | Inverse-square falloff and cosine incidence |
| `directional` | lux | Distance-independent illuminance and cosine incidence |
| `spot` | candela | Inverse-square falloff, cone attenuation and cosine incidence |
| `area` | watt | Unsupported; rejects the whole rig |
| `environment` | watt per square meter | Unsupported; rejects the whole rig |

The meter does not convert watts to photometric units because the contract does
not provide the spectral information needed for that conversion. It does not
model shadows, occlusion, bounce light, reflections, or renderer behavior.

## Example

A point light with 100 cd at `(0, 0, 2)` meters gives 25 lx at the origin on a
surface with normal `(0, 0, 1)`: `100 / 2² × cos(0) = 25`. Moving it to four
meters gives 6.25 lx. A directional light set to 80 lx contributes 80 lx at
any distance when its beam points toward the surface and the normal faces it.

The returned object has `complete`, `unit` (`"lux"`), `contributions` (entries
with `id`, `type`, and `lux`), `total_lux`, and `limitations`. A successful
result preserves a contribution entry for every light. If a rig contains an
area or environment light, or if its exact light records fail contract unit
validation, the operation raises an explicit error and returns no partial
total. A light coincident with the measured point is undefined for the
inverse-square model and is rejected.

## Use

Build a `Registry` from the exact resource bytes, get the rig reference with
`registry.reference(id, version)`, and pass that registry, reference, point,
and normal to `meter_rig(registry, rig_reference, point_world, normal_world)`.
See [look-development contracts](lookdev-contracts.md) for how to construct a
registry and preserve exact resource references.

This tool is suitable for offline comparisons and unit checks. It does not
prove that a renderer uses the same conventions or produces the same lighting.
