import json
import pathlib
import sys
import unittest

from jsonschema import Draft202012Validator

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
import review_bookmarks as review


def bookmark(**changes):
    value = dict(label='Front', position=[0, 1, 3], target=[0, 0, 0], up=[0, 1, 0],
                 fov_deg=50, projection='perspective', active_mode='orbit')
    value.update(changes)
    return value


def pin(**changes):
    value = dict(pin_id='pin-1', world_pos=[1, 2, 3], surface_normal=[0, 1, 0],
                 severity='minor', note='修正してください — café', resolved=True)
    value.update(changes)
    return value


class ReviewBookmarksTest(unittest.TestCase):
    def test_roundtrip_and_schemas(self):
        for schema in (review.BOOKMARKS_SCHEMA, review.ANNOTATIONS_SCHEMA):
            Draft202012Validator.check_schema(schema)
        data = {'schema_version': 1, 'bookmarks': [bookmark(label='二'), bookmark(label='一', projection='orthographic')]}
        annotations = {'schema_version': 1, 'annotations': [pin()]}
        for value, schema, dumps, loads in (
            (data, review.BOOKMARKS_SCHEMA, review.dumps_bookmarks, review.loads_bookmarks),
            (annotations, review.ANNOTATIONS_SCHEMA, review.dumps_annotations, review.loads_annotations),
        ):
            Draft202012Validator(schema).validate(value)
            self.assertEqual(loads(dumps(value)), value)
        self.assertEqual([b['label'] for b in review.loads_bookmarks(review.dumps_bookmarks(data))['bookmarks']], ['二', '一'])

    def test_large_camera_coordinates(self):
        data = {'schema_version': 1, 'bookmarks': [
            bookmark(position=[1e308, 0, 0], target=[1e308, 1e-100, 0], up=[0, 0, 1]),
            bookmark(position=[1e308, 0, 0], target=[-1e308, 0, 0])]}
        self.assertEqual(review.loads_bookmarks(review.dumps_bookmarks(data)), data)

    def test_integer_camera_direction_preserves_precision(self):
        position = [9007199254740993, 0, 0]
        target = [9007199254740994, 1, 0]
        for up in ([1, 1, 0], [-1, -1, 0]):
            data = {'schema_version': 1, 'bookmarks': [bookmark(position=position, target=target, up=up)]}
            with self.subTest(up=up), self.assertRaisesRegex(ValueError, 'parallel'):
                review.loads_bookmarks(json.dumps(data))
        data = {'schema_version': 1, 'bookmarks': [bookmark(position=position, target=target, up=[1, 0, 0])]}
        self.assertEqual(review.loads_bookmarks(review.dumps_bookmarks(data)), data)

    def test_integer_camera_direction_overflow(self):
        data = {'schema_version': 1, 'bookmarks': [
            bookmark(position=[10**308, 0, 0], target=[-(10**308), 0, 0], up=[0, 1, 0])]}
        self.assertEqual(review.loads_bookmarks(review.dumps_bookmarks(data)), data)

    def test_mixed_camera_direction_preserves_precision(self):
        for position, target in (([9007199254740993, 0, 0], [9007199254740994.0, 1, 0]),
                                 ([9007199254740994.0, 1, 0], [9007199254740993, 0, 0])):
            for up in ([1, 1, 0], [-1, -1, 0]):
                data = {'schema_version': 1, 'bookmarks': [bookmark(position=position, target=target, up=up)]}
                with self.subTest(position=position, up=up), self.assertRaisesRegex(ValueError, 'parallel'):
                    review.loads_bookmarks(json.dumps(data))
            data = {'schema_version': 1, 'bookmarks': [bookmark(position=position, target=target, up=[1, 0, 0])]}
            self.assertEqual(review.loads_bookmarks(review.dumps_bookmarks(data)), data)

    def test_authored_strings_are_utf8_encodable(self):
        for collection, factory, fields, validate, dumps, loads in (
            ('bookmarks', bookmark, ('label', 'active_mode'), review.validate_bookmarks, review.dumps_bookmarks, review.loads_bookmarks),
            ('annotations', pin, ('pin_id', 'severity', 'note'), review.validate_annotations, review.dumps_annotations, review.loads_annotations),
        ):
            for field in fields:
                for invalid in ('\ud800', '\udfff', '\ud800\udc00'):
                    data = {'schema_version': 1, collection: [factory(**{field: invalid})]}
                    with self.subTest(collection=collection, field=field, invalid=ascii(invalid)):
                        for operation in (lambda: validate(data), lambda: dumps(data)):
                            with self.assertRaises(ValueError):
                                operation()
                        # A JSON surrogate pair represents a valid Unicode character;
                        # only lone escapes must be rejected on input.
                        if len(invalid) == 1:
                            with self.assertRaises(ValueError):
                                loads(json.dumps(data))
                good = {'schema_version': 1, collection: [factory(**{field: '😀 café'})]}
                self.assertEqual(loads(dumps(good).encode('utf-8').decode('utf-8')), good)
                self.assertEqual(loads(json.dumps(good)), good)

    def test_invalid_camera(self):
        for changes in (dict(position=[0, 0, 0]), dict(up=[0, 2, 6]), dict(up=[0, 0, 0]),
                        dict(fov_deg=0), dict(fov_deg=180), dict(fov_deg=float('nan')),
                        dict(position=[0, float('inf'), 0]), dict(projection='fish'),
                        dict(active_mode=''), dict(label='x' * 129)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                review.dumps_bookmarks({'schema_version': 1, 'bookmarks': [bookmark(**changes)]})

    def test_invalid_annotations_and_strict_records(self):
        bad = [pin(world_pos=[0, float('nan'), 0]), pin(surface_normal=[0, 2, 0]),
               pin(note='x' * 4097), pin(resolved=1), pin(pin_id='')]
        for item in bad:
            with self.subTest(item=item), self.assertRaises(ValueError):
                review.dumps_annotations({'schema_version': 1, 'annotations': [item]})
        for data in ({'schema_version': 1, 'annotations': [pin(), pin()]},
                     {'schema_version': 2, 'annotations': []},
                     {'schema_version': 1, 'annotations': [], 'extra': 1},
                     {'schema_version': 1, 'annotations': [pin()] * 1001}):
            with self.subTest(data=str(data)[:100]), self.assertRaises(ValueError):
                review.dumps_annotations(data)
        with self.assertRaises(ValueError):
            review.loads_bookmarks('{"schema_version": 1, "schema_version": 1, "bookmarks": []}')
        with self.assertRaises(ValueError):
            review.loads_annotations('{"schema_version": 1, "annotations": [NaN]}')

    def test_bookmark_collection_limit(self):
        with self.assertRaises(ValueError):
            review.dumps_bookmarks({'schema_version': 1, 'bookmarks': [bookmark()] * 1001})


if __name__ == '__main__':
    unittest.main()
