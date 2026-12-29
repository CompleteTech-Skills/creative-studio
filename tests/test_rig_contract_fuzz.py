"""Seeded malformed document regression tests for the two 3D contract APIs."""
from copy import deepcopy
import json
from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from animation3d_contracts import validate_contract
from animation3d_test_helpers import samples
from rig_errors import RigError
from scene3d_contracts import validate_document

SEED = 20261224


def fixtures():
    result = {('animation', name): value for name, value in samples().items()}
    for name in ('shot', 'scene', 'prefab'):
        path = ROOT / 'examples' / 'scene3d-contracts' / ('example-' + name + '.json')
        result[('scene', name)] = json.loads(path.read_text(encoding='utf-8'))
    return result


def cases(documents):
    rng = random.Random(SEED)
    mutations = []

    def add(key, path, value, delete=False):
        mutations.append((key, path, value, delete))

    # The fixture top-level fields are required, except for the documented
    # optional fields; select only fields explicitly required by each contract.
    for key, doc in documents.items():
        for field in ('schema_version', 'kind', 'id', 'version'):
            if field in doc:
                add(key, (field,), None, True)

    clocks = [('animation', name, ('fps', part))
              for name in ('clip', 'project', 'sequence', 'render')
              for part in ('numerator', 'denominator')]
    clocks += [('scene', 'shot', ('fps', part)) for part in ('numerator', 'denominator')]
    numbers = clocks + [
        ('animation', 'clip', ('duration_frames',)),
        ('animation', 'render', ('width',)),
        ('animation', 'render', ('height',)),
        ('animation', 'interaction', ('start_frame',)),
        ('animation', 'sequence', ('shots', 0, 'duration_frames')),
        ('scene', 'shot', ('duration_frames',)),
        ('scene', 'shot', ('render', 'width')),
        ('scene', 'shot', ('render', 'samples')),
        ('scene', 'scene', ('revision',)),
    ]
    for family, name, path in numbers:
        for value in (0 if path[-1] not in ('start_frame', 'revision') else -1,
                      -rng.randint(2, 100000), 10**15 + rng.randrange(100000),
                      float('nan'), float('inf'), float('-inf'), None, [], {}, 'invalid', True):
            add((family, name), path, value)

    vectors = [
        ('animation', 'track', ('value', 'default_value')),
        ('animation', 'track', ('value', 'keys', 0, 'value')),
        ('animation', 'clip', ('tracks', 0, 'keys', 1, 'value')),
        ('animation', 'constraint', ('value', 'target_position')),
        ('animation', 'retarget', ('mappings', 0, 'rotation_offset')),
    ]
    for name in ('scene', 'prefab'):
        for index in (0, 1):
            for field in ('translation', 'rotation', 'scale'):
                vectors.append(('scene', name, ('nodes', index, 'transform', field)))
    for family, name, path in vectors:
        original = documents[(family, name)]
        for part in path:
            original = original[part]
        for value in (None, {}, 'vector', [], [0], list(original) + [0],
                      [float('nan')] + list(original)[1:],
                      [float('inf')] + list(original)[1:],
                      [float('-inf')] + list(original)[1:],
                      [10**12 + rng.randrange(100000)] + list(original)[1:]):
            add((family, name), path, value)

    paths = [
        ('animation', 'scene', ('scene_asset', 'path')),
        ('animation', 'render', ('project', 'path')),
        ('animation', 'retarget', ('source_rig', 'path')),
        ('animation', 'retarget', ('target_rig', 'path')),
        ('animation', 'state-machine', ('states', 0, 'clip', 'path')),
        ('scene', 'shot', ('scene', 'path')),
        ('scene', 'shot', ('dependencies', 0, 'path')),
        ('scene', 'scene', ('nodes', 1, 'asset', 'path')),
        ('scene', 'prefab', ('dependencies', 0, 'path')),
        ('scene', 'prefab', ('nodes', 1, 'asset', 'path')),
    ]
    for family, name, path in paths:
        for value in ('../escape.json', 'sub/../../escape.json', '/absolute.json',
                      'folder\\file.json', 'C:/file.json', 'con', '', None, [], {}):
            add((family, name), path, value)

    lists = [
        ('animation', 'clip', ('tracks',)), ('animation', 'clip', ('root_motion', 'translation_axes')),
        ('animation', 'track', ('value', 'keys')),
        ('animation', 'retarget', ('mappings',)), ('animation', 'sequence', ('shots',)),
        ('animation', 'interaction', ('participants',)),
        ('scene', 'scene', ('nodes',)), ('scene', 'scene', ('roots',)),
        ('scene', 'scene', ('cameras',)), ('scene', 'prefab', ('nodes',)),
        ('scene', 'prefab', ('roots',)), ('scene', 'shot', ('dependencies',)),
    ]
    for family, name, path in lists:
        for value in (None, {}, 'list', 42, True, [None], [42], [{}]):
            add((family, name), path, value)
    rng.shuffle(mutations)
    return mutations


class ContractFuzzTests(unittest.TestCase):
    def test_seeded_invalid_documents(self):
        documents = fixtures()
        for (family, name), document in documents.items():
            with self.subTest(seed=SEED, fixture=(family, name), field='original'):
                if family == 'animation':
                    validate_contract(document)
                else:
                    validate_document(document, name)

        mutations = cases(documents)
        self.assertGreaterEqual(len(mutations), 500)
        for (family, name), path, value, delete in mutations:
            with self.subTest(seed=SEED, fixture=(family, name), field=path,
                              mutation='delete' if delete else repr(value)):
                document = deepcopy(documents[(family, name)])
                parent = document
                for part in path[:-1]:
                    parent = parent[part]
                if delete:
                    del parent[path[-1]]
                else:
                    parent[path[-1]] = deepcopy(value)
                with self.assertRaises(RigError):
                    if family == 'animation':
                        validate_contract(document)
                    else:
                        validate_document(document, name)
