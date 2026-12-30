"""Bounded in-memory storage for immutable, versioned Animation3D clips."""
import json

from animation3d_contracts import KINDS, validate_contract
from rig_errors import object_hash, require


MAX_LIBRARY_CLIPS = 4096
MAX_LIBRARY_BYTES = 64 * 1024 * 1024


class Animation3DClipLibrary:
    """Store validated clips by exact ``(id, version)`` identity.

    The returned digest identifies the canonical JSON document, not a file's
    bytes. Stored documents are serialized and decoded on reads so callers
    cannot mutate the library through an input or a returned value.
    """

    def __init__(self, *, max_clips=MAX_LIBRARY_CLIPS, max_bytes=MAX_LIBRARY_BYTES):
        for value, highest in ((max_clips, MAX_LIBRARY_CLIPS), (max_bytes, MAX_LIBRARY_BYTES)):
            require(type(value) is int and 1 <= value <= highest, 'ANIMATION_LIMIT',
                    f'A clip library limit must be a whole number from 1 to {highest}.')
        self._max_clips, self._max_bytes = max_clips, max_bytes
        self._clips = {}
        self._bytes = 0

    def add(self, document: dict) -> str:
        """Validate and store a clip, returning its canonical document digest."""
        validate_contract(document)
        require(document['kind'] == KINDS['clip'], 'ANIMATION_KIND',
                'Expected an Animation3D clip.', stage='animation3d')
        payload = json.dumps(document, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
        digest = object_hash(document)
        identity = document['id'], document['version']
        known = self._clips.get(identity)
        if known is not None:
            require(known[0] == digest, 'ANIMATION_IDENTITY',
                    'Another clip document already has this ID and version.', asset=document['id'], stage='animation3d')
            return digest
        require(len(self._clips) < self._max_clips and self._bytes + len(payload) <= self._max_bytes,
                'ANIMATION_LIMIT', 'The clip library is full.', stage='animation3d')
        self._clips[identity] = digest, payload
        self._bytes += len(payload)
        return digest

    def entries(self) -> dict[tuple[str, str], str]:
        """Return exact identities and canonical document digests in sorted order."""
        return {identity: self._clips[identity][0] for identity in sorted(self._clips)}

    def get(self, identifier: str, version: str, digest: str) -> dict:
        """Return a detached document for an exact identity and digest."""
        identity = identifier, version
        found = self._clips.get(identity) if isinstance(identifier, str) and isinstance(version, str) else None
        require(found is not None, 'ANIMATION_REFERENCE',
                'The library has no clip with this ID and version.',
                asset=identifier if isinstance(identifier, str) else None, stage='animation3d')
        require(isinstance(digest, str) and found[0] == digest, 'ANIMATION_HASH',
                'The stored clip has a different document digest.', asset=identifier, stage='animation3d')
        return json.loads(found[1])

    def duplicate(self, identifier: str, version: str, digest: str,
                  new_identifier: str, new_version: str | None = None) -> str:
        """Copy a clip to a new ID, optionally choosing a new version.

        All authored content, including provenance, dependencies, fixture
        status, and tracks, is retained. Only identity fields are replaced.
        """
        document = self.get(identifier, version, digest)
        document['id'] = new_identifier
        if new_version is not None:
            document['version'] = new_version
        return self.add(document)
