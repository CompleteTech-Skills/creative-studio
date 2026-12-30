# Scene3D socket attachments and release

Scene sockets are authored nodes with `type: "socket"`. A socket belongs to one
owner node through the normal `parent` field. Its local transform describes the
socket frame relative to that owner. The socket's evaluated world matrix includes
the owner hierarchy and any supported constraint evaluation on that hierarchy.
Sockets are scene graph anchors; they are not discovered from a character rig,
skeleton or imported asset automatically.

A prop attachment records the owner ID, socket ID and an explicit transform
`offset`. The owner must exist, and the socket must be a socket node whose direct
parent is that owner. At evaluation, the prop world matrix is composed as
`socket_world @ offset @ prop_local`. Its regular parent remains relevant for
hierarchy and visibility, but does not replace the attachment transform authority.
The dependency graph checks parent, constraint and attachment edges together and
rejects cycles.

The graph editing API supports two placement choices when attaching a prop:

- Keep the prop's evaluated world pose at the moment of attachment. The graph
  computes an offset that preserves that pose relative to the current socket.
- Align deliberately by supplying an explicit socket-relative offset.

After attachment, changes to the owner or socket are reflected when the graph is
evaluated. Releasing an attachment preserves the prop's current evaluated world
pose. The release transform is converted through the prop's current parent, so a
parent that moved after attachment is accounted for. The graph preserves an
existing pivot when it can represent the resulting transform without distortion.

Attachment and release are revision-checked graph edits. Each operation validates
a private candidate and publishes through the normal graph commit path. A stale
revision, mismatched owner/socket, lock, evaluation cycle, competing constraint,
or transform that requires unsupported shear is rejected without changing the
document. After correcting the cause, a new edit can be attempted against the
current revision.

This API edits static SceneGraph base poses. It does not discover rig bones or
sockets, bake animation, evaluate animation clips, or perform a production handoff.
Those jobs remain with their respective owners.
