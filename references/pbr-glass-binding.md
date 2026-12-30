# Binding glass presets to dimensioned parts

`pbr_library_material3d.material3d_from_glass_preset` binds a supported
transmissive `soft_optics` preset as an explicit opt-in API. The caller supplies
a positive `thickness_meters` value. Thickness is a property of the actual part: presets do
not contain it, and the converter never guesses it. The opaque conversion path
continues to reject transmission and unsupported preset extensions.

For supported glass records, the resulting validated `material3d` retains the
preset ID and version and carries the preset's linear attenuation color,
attenuation distance in meters, IOR, roughness and transmission weight into the
LookDev surface. The caller's provenance and render policy are passed through
and validated. Keep the preset record as well when its evidence, references and
other library metadata are needed; conversion does not upgrade estimated values
to measurements.

The supported glass mapping is deliberately narrow. The record must validate,
be transmissive soft optics, and provide attenuation color and a positive
attenuation distance. Part thickness must be finite and positive in meters.
Other active lobes, preset extension payloads, opaque records and incompatible
surface combinations are rejected instead of being silently discarded. In
particular, the glTF adapter refuses positive-thickness volume with zero
transmission or double-sided shading.

To translate the resolved material with `lookdev_gltf_pbr.translate_material`,
supply the complete mesh-to-world 3×3 linear transform, including unit
conversion. For volume, the adapter accepts positive uniform axis-aligned scale
only. It converts the caller's world-meter thickness to mesh-local
`thicknessFactor` by dividing by that scale; a scale of 2 therefore halves the
factor while attenuation distance remains in meters. Rotation, shear,
reflection, nonuniform scale, or a missing transform must be baked or rejected
before translation. Use the translated material with geometry carrying that
same transform.

The glass preset IOR, roughness, transmission and attenuation values are
estimated library evidence. Contract validation and glTF factor translation
check numerical structure and preservation; they do not execute shaders,
calibrate a real glass sample, or provide visual review or production approval.
