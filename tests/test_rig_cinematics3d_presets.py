"""Vintage preset closure and display-sample preview."""
from pathlib import Path
from hashlib import sha256
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cinematics3d_contracts import Registry
from cinematics3d_presets import preview, revise_vintage_grain, vintage_grain
from rig_errors import RigError, decode_json


def root_reference(documents):
    preset = decode_json(documents['vintage/preset.json'])
    return Registry(list(documents.items())).reference(preset['id'], preset['version'])


class VintagePresetTests(unittest.TestCase):
    def setUp(self):
        self.image = [[(0.5, 0.4, 0.3, 1.0), (0.2, 0.3, 0.4, 0.0)]]

    def test_reproducible_documents_and_preview(self):
        docs = vintage_grain(seed=42, strength=0.7)
        self.assertEqual(docs, vintage_grain(seed=42, strength=0.7))
        result = preview(docs, self.image, frame=3)
        self.assertEqual(result, preview(docs, self.image, frame=3))
        self.assertNotEqual(result['pixels'], self.image)
        self.assertFalse(result['admission']['admitted'])
        self.assertFalse(result['admission']['executed'])
        self.assertEqual(result['pixels'][0][1], self.image[0][1])
        supported = preview(docs, self.image, frame=3, capabilities={'film-grain': 'supported'})
        self.assertTrue(supported['admission']['admitted'])
        self.assertFalse(supported['admission']['executed'])
        self.assertEqual(result['pixels'], supported['pixels'])

    def test_settings_update_all_dependent_bytes_and_pixels(self):
        original = vintage_grain(seed=42, strength=0.7)
        for options in ({'seed': 43, 'strength': 0.7}, {'seed': 42, 'strength': 0.4}):
            changed = vintage_grain(**options)
            self.assertEqual(set(original), set(changed))
            for path in original:
                self.assertNotEqual(original[path], changed[path], path)
            self.assertNotEqual(preview(original, self.image, 3)['pixels'], preview(changed, self.image, 3)['pixels'])

    def test_referenced_bytes_must_match(self):
        docs = vintage_grain()
        for path in ('vintage/effect.json', 'vintage/stack.json'):
            bad = dict(docs)
            bad[path] += b' '
            with self.subTest(path=path), self.assertRaises(RigError):
                Registry(list(bad.items()))
            with self.assertRaises(RigError):
                preview(bad, self.image, 0)

    def test_bypass_and_validation(self):
        docs = vintage_grain(bypass=True)
        self.assertEqual(preview(docs, self.image, 0)['pixels'], self.image)
        for options in ({'seed': -1}, {'seed': True}, {'strength': 1.1}, {'strength': float('nan')}, {'bypass': 1}):
            with self.subTest(options=options), self.assertRaises((RigError, ValueError)):
                vintage_grain(**options)
        with self.assertRaises(ValueError):
            preview(docs, [[(2, 0, 0, 1)]], 0)
        with self.assertRaises(ValueError):
            preview(docs, self.image, -1)

    def test_revision_roundtrip_and_prior_selection(self):
        original = vintage_grain(seed=42, strength=0.7)
        original['vintage/preset.json'] += b'\n '
        captured_original = dict(original)
        prior = root_reference(original)
        original_preview = preview(original, self.image, 3)
        edited, edit_ref = revise_vintage_grain(
            original, prior, version='2.0.0', strength=0.4)
        captured_edit = dict(edited)
        documents, bypass_ref = revise_vintage_grain(
            edited, edit_ref, version='2.0.1', bypass=True)

        self.assertEqual(original, captured_original)
        self.assertEqual(edited, captured_edit)
        self.assertEqual(len(edited.keys() - original.keys()), 3)
        self.assertEqual(len(documents.keys() - edited.keys()), 3)
        self.assertEqual({path: documents[path] for path in edited}, captured_edit)
        self.assertEqual({path: documents[path] for path in original}, captured_original)
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            for path, payload in documents.items():
                destination = folder / path
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(payload)
            reopened = {path.relative_to(folder).as_posix(): path.read_bytes()
                        for path in folder.rglob('*.json')}

        self.assertEqual(reopened, documents)
        registry = Registry(list(reopened.items()))
        self.assertEqual(registry.get(edit_ref)['previous'], prior)
        self.assertEqual(registry.get(bypass_ref)['previous'], edit_ref)
        changed = preview(reopened, self.image, 3, preset_reference=edit_ref,
                          capabilities={'film-grain': 'supported'})
        bypassed = preview(reopened, self.image, 3, preset_reference=bypass_ref)
        reverted = preview(reopened, self.image, 3, preset_reference=prior)
        self.assertEqual(changed['pixels'], preview(vintage_grain(seed=42, strength=0.4), self.image, 3)['pixels'])
        self.assertNotEqual(changed['pixels'], original_preview['pixels'])
        self.assertEqual(bypassed['pixels'], self.image)
        self.assertEqual(reverted, original_preview)
        self.assertEqual(preview(reopened, self.image, 3), original_preview)
        self.assertTrue(changed['admission']['admitted'])
        for result in (changed, bypassed, reverted):
            self.assertEqual(result['preview'], 'straight display RGBA samples')
            self.assertFalse(result['rendered'])
            self.assertFalse(result['admission']['executed'])

    def test_revisions_require_exact_ancestor_bytes(self):
        original = vintage_grain()
        prior = root_reference(original)
        documents, edited = revise_vintage_grain(
            original, prior, version='2.0.0', seed=1)
        modified = dict(documents)
        modified[prior['path']] += b' '
        missing = dict(documents)
        del missing[prior['path']]
        for label, bad in (('modified', modified), ('missing', missing)):
            with self.subTest(ancestor=label):
                with self.assertRaises(RigError):
                    preview(bad, self.image, 3, preset_reference=edited)
                with self.assertRaises(RigError):
                    revise_vintage_grain(bad, edited, version='2.0.1')

        wrong_reference = dict(prior, sha256='0' * 64)
        with self.assertRaises(RigError):
            preview(documents, self.image, 3, preset_reference=wrong_reference)
        with self.assertRaises(RigError):
            revise_vintage_grain(original, wrong_reference, version='2.0.0')

    def test_revision_version_must_advance(self):
        original = vintage_grain()
        prior = root_reference(original)
        with self.assertRaises(RigError) as error:
            revise_vintage_grain(original, prior, version='0.9.0')
        self.assertEqual(error.exception.report['code'], 'CINEMATICS_HISTORY')
        with self.assertRaises(ValueError):
            revise_vintage_grain(original, prior, version=prior['version'])

    def test_revision_rejects_portable_file_directory_conflicts(self):
        version = '2.0.0'
        directory = 'vintage/revisions/' + sha256(version.encode('ascii')).hexdigest()
        for path in ('vintage/revisions', 'VINTAGE/Revisions',
                     directory + '/EFFECT.JSON/parent.json', directory + '/EFFECT.JSON'):
            with self.subTest(path=path):
                documents = vintage_grain()
                documents[path] = documents.pop('vintage/preset.json')
                preset = decode_json(documents[path])
                prior = Registry(list(documents.items())).reference(preset['id'], preset['version'])
                with self.assertRaises(ValueError):
                    revise_vintage_grain(documents, prior, version=version)

        documents = vintage_grain()
        documents['vintage/revisions-extra'] = documents.pop('vintage/preset.json')
        preset = decode_json(documents['vintage/revisions-extra'])
        prior = Registry(list(documents.items())).reference(preset['id'], preset['version'])
        revise_vintage_grain(documents, prior, version=version)

    def test_revision_rejects_differently_cased_shared_directories(self):
        version = '2.0.0'
        digest = sha256(version.encode('ascii')).hexdigest()
        for path in ('Vintage/parent.json', 'vintage/Revisions/parent.json',
                     f'vintage/revisions/{digest.upper()}/parent.json'):
            with self.subTest(path=path):
                documents = vintage_grain()
                documents[path] = documents.pop('vintage/preset.json')
                preset = decode_json(documents[path])
                prior = Registry(list(documents.items())).reference(preset['id'], preset['version'])
                with self.assertRaises(ValueError):
                    revise_vintage_grain(documents, prior, version=version)


if __name__ == '__main__':
    unittest.main()
