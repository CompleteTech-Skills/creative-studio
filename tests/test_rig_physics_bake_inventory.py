"""Final descriptor-relative inventory checks for bake and demonstration output."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import atomic_publish
import physics_backends as physics
import physics_publication as publication

CACHE = Path(__file__).resolve().parent / 'results/physics-backends-20261024/pybullet-demo/cache'


@unittest.skipUnless(atomic_publish.private_stage_fd_supported(), 'descriptor staging unavailable')
class FinalBakeInventoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.foreign = self.root / 'unrelated.txt'
        self.foreign.write_text('preserve me')
        manifest = json.loads((CACHE / 'cache.json').read_bytes())
        world = json.loads((CACHE / 'world.json').read_bytes())
        self.backend = physics.BlenderBackend()
        self.backend.backend_id = 'pybullet'
        token = 'retained'
        info = CACHE.stat()
        self.backend._owned[token] = dict(
            root=CACHE, inode=(info.st_dev, info.st_ino), world=world,
            inventory={str(i): {'sha256': digest} for i, digest in enumerate(manifest['upstream_hashes'])})
        self.result = physics.SimulationResult(
            token, CACHE, manifest['world_sha256'], manifest['backend'], tuple(manifest['files']),
            manifest['usage'], {}, manifest['fixture'])
        self.backend._results[token] = self.result
        self.backend._prepare = lambda world, payloads, cleanup: type('Prepared', (), {'root': CACHE})()
        self.backend.simulate = lambda prepared, **kwargs: self.result

    def publish(self, kind, destination):
        if kind == 'bake':
            return self.backend.bake(self.result, destination)
        return physics.demonstrate(destination, self.backend)

    def test_final_bake_and_demo_payload_reject_inventory_changes(self):
        original_verify = publication._verify_payload
        for kind in ('bake', 'demo'):
            for change in ('added', 'removed', 'linked'):
                with self.subTest(kind=kind, change=change):
                    destination = self.root / f'{kind}-{change}'
                    self.foreign.write_text('preserve me')

                    def mutate_final_payload(fd, expected):
                        # The demonstration invokes this hook for nested publishers too.
                        if kind == 'demo' and 'acceptance.json' not in expected:
                            return original_verify(fd, expected)
                        if kind == 'bake' and 'cache.json' not in expected:
                            return original_verify(fd, expected)
                        if change == 'added':
                            added = os.open('unlisted.txt', os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                                            0o600, dir_fd=fd)
                            os.close(added)
                        else:
                            target = 'cache/states.json' if kind == 'demo' else 'states.json'
                            parent = os.dup(fd)
                            try:
                                parts = target.split('/')
                                for part in parts[:-1]:
                                    child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                                                    dir_fd=parent)
                                    os.close(parent)
                                    parent = child
                                os.unlink(parts[-1], dir_fd=parent)
                                if change == 'linked':
                                    os.symlink('missing-target', parts[-1], dir_fd=parent)
                            finally:
                                os.close(parent)
                        return original_verify(fd, expected)

                    with patch.object(publication, '_verify_payload', side_effect=mutate_final_payload):
                        with self.assertRaises(physics.BackendError) as caught:
                            self.publish(kind, destination)
                    self.assertEqual(caught.exception.report['code'], 'PHYSICS_PUBLICATION_UNAVAILABLE')
                    self.assertFalse(destination.exists())
                    self.assertEqual(self.foreign.read_text(), 'preserve me')

    def test_unmodified_bake_and_demo_publish_and_reopen_cache(self):
        for kind in ('bake', 'demo'):
            with self.subTest(kind=kind):
                destination = self.root / f'{kind}-control'
                report = self.publish(kind, destination)
                self.assertEqual(report['status'], 'baked-and-verified' if kind == 'bake' else 'executed-and-verified')
                cache = destination if kind == 'bake' else destination / 'cache'
                self.assertEqual(physics.verify_cache(cache)['status'], 'hash-and-contract-verified')
                self.assertEqual(self.foreign.read_text(), 'preserve me')
