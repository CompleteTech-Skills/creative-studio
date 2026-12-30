# Contact continuity across a clip cut

`continuity_contacts.py` measures corresponding planted end effectors at two
exact animation samples. It uses the native rig evaluator with constraints and
contacts enabled, then recomputes forward kinematics from each final pose after
all contact chains have run. The measurement does not edit clips, move targets,
repair motion, or waive continuity rules.

Call `compare_contact_boundaries(rig, clip_a, sample_a, clip_b, sample_b,
chain_pairs, world_a=..., world_b=...)`. Each clip may be its rig clip ID or a
clip object. `chain_pairs` is a mapping from a shared label to the outgoing and
incoming IK chain IDs, such as `{'left-foot': ('left-leg', 'left-leg')}`.
Sample times must be inside their clips; they are not silently clamped. Omitted
world mappings mean identity matrices.

## Inputs and coordinate mapping

Provide the native rig, each clip identity and exact sample time, an explicit
pairing of the contact chains that represent the same foot or hand, and one
finite 4 by 4 affine mapping for each sample into a shared world coordinate
system. The chain pairing is authored input: a chain with a similar name is not
assumed to be the same contact. Both mappings must use the rig's canonical
right-handed, +Y-up, +Z-forward meter coordinates at their input, and express
the result in the same world basis and units. Apply each mapping to the final
FK endpoint and the corresponding native contact target before comparing them.
This makes an origin translation explicit and prevents unrelated clip-local
origins from appearing as foot drift.

## Measurements and status

Each result in `contacts` identifies the shared label, both clip IDs, exact
sample times, chain IDs, and active contact IDs. It reports two values
independently:

- **Cut displacement** is the distance between the two mapped final FK end
  effector positions.
- **Target error** is the distance from each mapped final FK position to that
  sample's mapped native contact target.

A small cut displacement does not imply that either endpoint meets its target;
both target errors may be large. Likewise, good target errors on both sides do
not imply a continuous cut if the targets differ. Solver residuals alone are
not used as endpoint measurements because a later chain can move an earlier
chain's endpoint.

`displacement_m` is `null` unless both sides were measured. Each target error
is `null` if that sample could not be measured. Each result has an explicit
status. A missing matching chain, no active contact at the requested time, or
a failed or unreachable contact solve is reported with its identity and
reason; it is never represented as zero displacement or zero target error.
Native contact intervals are half-open: `start <= time < end`. The native
evaluator additionally treats a contact whose `end` equals the clip duration
as active at that exact terminal sample. An interior endpoint at `end` is
released and therefore cannot be measured as an active planted contact.

The output is measurement evidence for the supplied rigs, clips, samples,
chain correspondence, and mappings. It does not establish visual review,
production approval, or continuity outside the requested samples.
