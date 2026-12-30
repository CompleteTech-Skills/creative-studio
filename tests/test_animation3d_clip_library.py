"""Named Animation3D clips retain exact, detached versions in bounded memory."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from animation3d_clip_library import Animation3DClipLibrary
from animation3d_registry import sample_track
from rig_errors import RigError

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / 'examples' / 'animation3d-contracts' / 'clip.json'


def example_clip():
    return json.loads(EXAMPLE.read_text(encoding='utf-8'))


def canonical_size(value):
    return len(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8'))


class Animation3DClipLibraryTests(unittest.TestCase):
    def refuses(self, code, function, *args, **kwargs):
        with self.assertRaises(RigError) as refused:
            function(*args, **kwargs)
        self.assertEqual(refused.exception.report['code'], code)

    def test_example_clip_versions_are_independently_selected_and_repeat_add_is_idempotent(self):
        library = Animation3DClipLibrary()
        first = example_clip()
        digest = library.add(first)
        self.assertEqual(library.add(deepcopy(first)), digest)
        second = deepcopy(first)
        second['version'] = '1.1.0'
        second['tracks'][0]['keys'][-1]['value'] = [2, 0, 0]
        second_digest = library.add(second)
        self.assertNotEqual(digest, second_digest)
        self.assertEqual(library.get('clip', '1.0.0', digest), first)
        self.assertEqual(library.get('clip', '1.1.0', second_digest), second)
        self.assertEqual(list(library.entries()), [('clip', '1.0.0'), ('clip', '1.1.0')])
        conflict = deepcopy(first)
        conflict['name'] = 'Different contents at same version'
        self.refuses('ANIMATION_IDENTITY', library.add, conflict)

    def test_nested_input_and_return_mutations_cannot_change_stored_content(self):
        library = Animation3DClipLibrary()
        source = example_clip()
        digest = library.add(source)
        source['tracks'][0]['keys'][0]['value'][0] = 8
        source['provenance']['sources'].append({'name': 'changed'})
        fetched = library.get('clip', '1.0.0', digest)
        fetched['tracks'][0]['keys'][0]['value'][1] = 9
        fetched['provenance']['sources'].append({'name': 'changed'})
        self.assertEqual(library.get('clip', '1.0.0', digest), example_clip())

    def test_digest_is_required_and_malformed_keys_are_refused(self):
        library = Animation3DClipLibrary()
        digest = library.add(example_clip())
        self.refuses('ANIMATION_HASH', library.get, 'clip', '1.0.0', '0' * 64)
        self.refuses('ANIMATION_REFERENCE', library.get, 'missing', '1.0.0', digest)
        for identifier, version in (('', '1.0.0'), ('clip', '01.0.0'), ('clip/other', '1.0.0'), ('clip', '1.0')):
            with self.subTest(identifier=identifier, version=version):
                self.refuses('ANIMATION_REFERENCE', library.get, identifier, version, digest)
        self.refuses('ANIMATION_HASH', library.get, 'clip', '1.0.0', 'not-a-digest')

    def test_copy_gets_a_new_identity_and_preserves_clip_payload(self):
        library = Animation3DClipLibrary()
        clip = example_clip()
        clip['dependencies'] = [dict(id='rig', version='2.0.0', path='rig/rig.json', sha256='a' * 64, kind='rig')]
        digest = library.add(clip)
        copied_digest = library.duplicate('clip', '1.0.0', digest, 'copy', '1.0.0')
        expected = deepcopy(clip)
        expected['id'] = 'copy'
        self.assertEqual(library.get('copy', '1.0.0', copied_digest), expected)
        self.assertEqual(library.get('clip', '1.0.0', digest), clip)

    def test_capacity_counts_entries_and_aggregate_canonical_content_bytes(self):
        clip = example_clip()
        size = canonical_size(clip)
        count_limited = Animation3DClipLibrary(max_clips=1, max_bytes=size * 2)
        count_limited.add(clip)
        second = deepcopy(clip)
        second['version'] = '2.0.0'
        self.refuses('ANIMATION_LIMIT', count_limited.add, second)
        byte_limited = Animation3DClipLibrary(max_clips=2, max_bytes=size)
        byte_limited.add(clip)
        self.refuses('ANIMATION_LIMIT', byte_limited.add, second)

    def test_retrieved_channel_can_be_sampled(self):
        library = Animation3DClipLibrary()
        digest = library.add(example_clip())
        track = library.get('clip', '1.0.0', digest)['tracks'][0]
        registry = SimpleNamespace(_validated_track_entry=lambda value: {'owner': 'rig', 'source': {'kind': 'rig'}})
        self.assertEqual(sample_track(track, {'frame': 12, 'subframe_ticks': 0}, registry), [0.5, 0.0, 0.0])


if __name__ == '__main__':
    unittest.main()
