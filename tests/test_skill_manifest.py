"""The skill entry point stays loadable, consistently named and fully linked."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The strictest supported harness refuses a larger entry point at small context sizes.
MAX_ENTRY_POINT_CHARS = 15_000
REFERENCE_GUIDES = ('3d-foundations.md', 'acoustic-contracts.md', 'camera3d-stereo-contracts.md',
                    'cast-production.md', 'decomposition-foreground.md', 'lookdev-gaffer.md',
                    'rig-workflow.md', 'state-selection.md', 'style-selection.md', 'storyboard-dopesheet.md',
                    'vfx2d-bubbles.md')
LINK = re.compile(r'\]\(([^)\s]+)\)')


def read(relative):
    return (ROOT / relative).read_text(encoding='utf-8')


def local_links(text):
    targets = (target.split('#', 1)[0] for target in LINK.findall(text) if '://' not in target)
    return [target for target in targets if target]


class SkillManifestTests(unittest.TestCase):
    def setUp(self):
        self.skill = read('SKILL.md')
        self.name = re.search(r'(?m)^name: (\S+)$', self.skill).group(1)

    def test_foundations_pair_guides_with_their_validators(self):
        foundations = self.skill.split('## 3D document foundations\n', 1)[1].split('\n## ', 1)[0]
        validators = (
            ('model3d/blender-named-parts', 'model3d.py validate --file MANIFEST --root PROJECT_ROOT'),
            ('pbr-material-presets', 'pbr_library_contracts.py validate --file FILE'),
            ('botany-contracts', 'botany.py validate --file FILE'),
            ('cinematics3d-contracts', 'cinematics3d_contracts.py --validate FILE'),
            ('camera3d-stereo-contracts', 'camera3d_stereo.py validate --file FILE'),
            ('acoustic-contracts', 'acoustic.py validate --file FILE'),
            ('cloth-pattern-contracts', 'cloth_pattern.py validate --file FILE'),
        )
        for guide, command in validators:
            with self.subTest(guide=guide):
                target = f'references/{guide}.md'
                self.assertEqual(local_links(foundations).count(target), 1)
                entries = [line for line in foundations.splitlines() if target in local_links(line)]
                self.assertEqual(len(entries), 1)
                validator = f'python scripts/{command}'
                self.assertIn(validator, entries[0])
                self.assertEqual(foundations.count(validator), 1)

    def test_audio_capabilities_pair_each_command_with_its_guide_once(self):
        contracts = read('docs/capabilities.md').split('## Other contracts\n', 1)[1].split('\n## ', 1)[0]
        self.assertEqual(local_links(contracts).count('../references/acoustic-contracts.md'), 1)
        for command, status, guide in (
            ('acoustic.py validate --file FILE', 'Contract only', 'acoustic-contracts.md'),
            ('midi_smf.read_smf(path)', 'Works', 'midi-contracts.md'),
            ('midi_seq.py validate --file FILE', 'Contract only', 'midi-contracts.md'),
        ):
            with self.subTest(command=command):
                rows = [line for line in contracts.splitlines() if f'`{command}`' in line]
                self.assertEqual(len(rows), 1)
                self.assertIn(f'| {status} |', rows[0])
                self.assertIn('../references/' + guide, local_links(rows[0]))

    def test_entry_point_fits_the_smallest_read_budget(self):
        # Count UTF-16 units, as the harness does; these documents contain no CJK text.
        # read_text normalizes newlines, but a Windows checkout can contain CRLF.
        for newline in ('\n', '\r\n'):
            with self.subTest(newline=newline):
                text = self.skill.replace('\n', newline)
                size = len(text.encode('utf-16-le')) // 2
                self.assertLessEqual(size, MAX_ENTRY_POINT_CHARS,
                                     'move detail from SKILL.md into references/')

    def test_reference_map_keeps_duplicate_and_operations_guides(self):
        reference_map = self.skill.split('## Reference map\n', 1)[1].split('\n## ', 1)[0]
        links = LINK.findall(reference_map)
        for guide in ('asset-library-versions.md#duplicate-as-a-new-asset',
                      'portability-and-operations.md', 'studio-artifact-cache.md'):
            with self.subTest(guide=guide):
                self.assertEqual(links.count('references/' + guide), 1)

    def test_duplicate_and_archive_links_fit_the_entry_point(self):
        links = LINK.findall(self.skill)
        self.assertEqual(links.count('references/asset-library-versions.md#duplicate-as-a-new-asset'), 1)
        self.assertEqual(links.count('references/render3d-archives.md'), 1)
        self.assertLess(len(self.skill), MAX_ENTRY_POINT_CHARS)

    def test_name_matches_the_documented_installation_and_invocation(self):
        readme = read('README.md')
        installed = re.findall(r'git clone \S+ "[^"]*/skills/([^"/]+)"', readme)
        self.assertEqual(installed, [self.name])
        invoked = set(re.findall(r'Use \$([a-z0-9-]+)', readme + read('agents/openai.yaml')))
        self.assertEqual(invoked, {self.name})
        self.assertIn(f'`{self.name}`', read('CONTRIBUTING.md'))

    def test_reference_guides_are_linked_directly_from_the_entry_point(self):
        links = local_links(self.skill)
        for guide in (*REFERENCE_GUIDES, 'lookdev-cube-lut.md'):
            with self.subTest(guide=guide):
                self.assertIn('references/' + guide, links)

    def test_new_asset_library_and_cinematics_guides_are_linked_from_their_entries(self):
        links = local_links(self.skill)
        self.assertIn('references/asset-library-cli.md', links)
        cinematics = [line for line in self.skill.splitlines() if line.startswith('- **Cinematics:**')]
        self.assertEqual(len(cinematics), 1)
        self.assertIn('references/cinematics3d-lens-finish.md', local_links(cinematics[0]))

    def test_readme_leads_to_stereo_and_midi_contracts(self):
        self.assertIn('docs/capabilities.md', local_links(read('README.md')))
        links = local_links(read('docs/capabilities.md'))
        self.assertIn('../references/midi-contracts.md', links)
        self.assertIn('../references/camera3d-stereo-contracts.md', links)

    def test_stereo_validation_is_a_camera_contract(self):
        cameras = read('docs/capabilities.md').split(
            '## 3D models, scenes, materials, cameras\n', 1)[1].split('\n## ', 1)[0]
        rows = [line for line in cameras.splitlines()
                if '../references/camera3d-stereo-contracts.md' in local_links(line)]
        self.assertEqual(len(rows), 1)
        self.assertIn('| Contract only | `camera3d_stereo.py validate --file FILE` |', rows[0])

    def test_reference_map_links_end_vision_index(self):
        reference_map = self.skill.split('## Reference map\n', 1)[1].split('\n## ', 1)[0]
        self.assertIn('references/end-vision-index.md', local_links(reference_map))

    def test_entry_point_has_no_merge_conflicts(self):
        self.assertNotRegex(self.skill, r"(?m)^(?:<{7}|={7}|>{7})(?: |$)")

    def test_purpose_keeps_pet_and_production_guidance_once(self):
        opening, heading, rest = self.skill.partition('\n## Purpose\n')
        self.assertTrue(heading)
        purpose = rest.partition('\n## ')[0]
        for path in ('profiles/codex-v1.json', 'scripts/production.py'):
            with self.subTest(path=path):
                self.assertNotIn(path, opening)
                self.assertEqual(purpose.count(path), 1)

    def test_reference_map_links_timing_charts_once(self):
        reference_map = self.skill.split('## Reference map\n', 1)[1].split('\n## ', 1)[0]
        self.assertEqual(local_links(reference_map).count('references/storyboard-dopesheet.md'), 1)

    def test_entry_point_keeps_bevel_and_timing_guides(self):
        links = local_links(self.skill)
        for guide in ('vector-svg-bevel.md', 'storyboard-dopesheet.md'):
            with self.subTest(guide=guide):
                self.assertEqual(links.count('references/' + guide), 1)

    def test_reference_map_keeps_timing_and_silent_video_guides(self):
        reference_map = self.skill.split('## Reference map\n', 1)[1].split('\n## ', 1)[0]
        for guide in ('storyboard-dopesheet.md', 'silent-video.md', 'silent-video-composite.md'):
            with self.subTest(guide=guide):
                self.assertEqual(local_links(reference_map).count('references/' + guide), 1)

    def test_reference_map_and_capabilities_link_all_vfx2d_guides(self):
        reference_map = self.skill.split('## Reference map\n', 1)[1].split('\n## ', 1)[0]
        links = local_links(reference_map)
        self.assertIn('docs/capabilities.md', local_links(read('README.md')))
        capabilities = read('docs/capabilities.md').splitlines()
        for effect in ('bubbles', 'compositor', 'particles', 'squash'):
            guide = f'references/vfx2d-{effect}.md'
            with self.subTest(guide=guide):
                self.assertEqual(links.count(guide), 1)
                rows = [row for row in capabilities if f'`vfx2d_{effect}.py`' in row]
                self.assertEqual(len(rows), 1)
                self.assertIn('../' + guide, local_links(rows[0]))

    def test_3d_foundations_keep_model_lighting_and_verification_guides(self):
        foundations = self.skill.split("## 3D document foundations\n", 1)[1].split("\n## ", 1)[0]
        self.assertNotRegex(foundations, r"(?m)^(?:<<<<<<<|=======|>>>>>>>)")
        links = local_links(foundations)
        for guide in (
            "references/3d-animation-poses.md",
            "references/model3d/ply.md",
            "references/model3d/collider-vertex-limit-status.md",
            "references/lookdev-gaffer.md",
            "references/lookdev-hdri.md",
            "references/render3d-verification.md",
            "references/render3d-archives.md",
            "references/model3d/blender-named-parts.md",
        ):
            with self.subTest(guide=guide):
                self.assertIn(guide, links)

    def test_single_models_entry_links_all_model_guides(self):
        foundations = self.skill.split("## 3D document foundations\n", 1)[1].split("\n## ", 1)[0]
        entries = [line for line in self.skill.splitlines() if line.startswith("- **Models:**")]
        self.assertEqual(len(entries), 1)
        self.assertIn(entries[0], foundations.splitlines())
        links = local_links(entries[0])
        for guide in ("model3d-contracts.md", "model3d/mesh-foundation.md", "model3d/ply.md",
                      "model3d/blender-named-parts.md", "model3d/collider-vertex-limit-status.md"):
            with self.subTest(guide=guide):
                self.assertIn("references/" + guide, links)

    def test_reference_map_links_continuity_replay_guide(self):
        reference_map = self.skill.split('## Reference map\n', 1)[1].split('\n## ', 1)[0]
        self.assertIn('references/continuity-temporal.md', local_links(reference_map))

    def test_reference_map_links_rig_comparison_guide(self):
        reference_map = self.skill.split('## Reference map\n', 1)[1].split('\n## ', 1)[0]
        self.assertIn('references/continuity-rig-comparison.md', local_links(reference_map))

    def test_reference_map_links_foreground_compositor_and_vector_guides(self):
        reference_map = self.skill.split('## Reference map\n', 1)[1].split('\n## ', 1)[0]
        links = local_links(reference_map)
        for guide in ('character-decomposition.md', 'decomposition-foreground.md',
                      'vfx2d-compositor.md', 'vector-rig2d-contracts.md'):
            with self.subTest(guide=guide):
                self.assertEqual(links.count('references/' + guide), 1)

    def test_reference_guides_are_listed_once_in_their_workflow_sections(self):
        for heading, guide in (('Reference map', 'decomposition-foreground.md'),
                               ('3D document foundations', 'acoustic-contracts.md'),
                               ('3D document foundations', 'camera3d-stereo-contracts.md'),
                               ('3D document foundations', 'lookdev-gaffer.md')):
            with self.subTest(guide=guide):
                self.assertEqual(REFERENCE_GUIDES.count(guide), 1)
                section = self.skill.split(f'## {heading}\n', 1)[1].split('\n## ', 1)[0]
                self.assertEqual(local_links(section).count('references/' + guide), 1)

    def test_materials_entry_links_both_pbr_guides(self):
        foundations = self.skill.split('## 3D document foundations\n', 1)[1].split('\n## ', 1)[0]
        entries = [line for line in self.skill.splitlines() if line.startswith('- **Materials**')]
        self.assertEqual(len(entries), 1)
        self.assertIn(entries[0], foundations.splitlines())
        links = local_links(entries[0])
        for guide in ('pbr-material-presets.md', 'lookdev-procedural-textures.md'):
            with self.subTest(guide=guide):
                self.assertEqual(links.count('references/' + guide), 1)
        self.assertIn('python scripts/pbr_library_contracts.py validate --file', entries[0])

    def test_foundations_keep_model_and_material_commands_with_their_guides(self):
        foundations = self.skill.split('## 3D document foundations\n', 1)[1].split('\n## ', 1)[0]
        for label, command, guide in (
            ('Models', 'model3d_optimization.py --help', 'model3d/optimization.md'),
            ('Materials', 'pbr_library_contracts.py validate --file FILE', 'pbr-material-presets.md'),
        ):
            with self.subTest(label=label):
                entries = [line for line in foundations.splitlines() if re.match(rf'- \*\*{label}:?\*\*', line)]
                self.assertEqual(len(entries), 1)
                self.assertIn(f'`python scripts/{command}`', entries[0])
                self.assertIn('references/' + guide, local_links(entries[0]))

    def test_models_link_to_ply_guide(self):
        models = next(line for line in self.skill.splitlines() if line.startswith('- **Models:**'))
        self.assertIn('references/model3d/ply.md', local_links(models))

    def test_plant_validation_in_capabilities(self):
        rows = [line for line in read('docs/capabilities.md').splitlines()
                if '../references/botany-contracts.md' in local_links(line)]
        self.assertEqual(len(rows), 1)
        self.assertIn('| Contract only | `botany.py validate --file FILE` |', rows[0])

    def test_merge_keeps_partner_gaze_and_nla_capabilities(self):
        capabilities = read('docs/capabilities.md').splitlines()
        expected = (
            ('`animation3d_partner_gaze`', '../references/animation3d-partner-gaze.md'),
            ('`nla_animation.py capabilities`', '../references/3d-animation-contracts.md'),
        )
        for command, guide in expected:
            with self.subTest(command=command):
                rows = [row for row in capabilities if command in row]
                self.assertEqual(len(rows), 1)
                self.assertIn(guide, local_links(rows[0]))

    def test_local_links_resolve(self):
        for document in ('SKILL.md', *('references/' + guide for guide in REFERENCE_GUIDES)):
            links = local_links(read(document))
            self.assertTrue(links, document)
            for target in links:
                with self.subTest(document=document, target=target):
                    self.assertTrue((ROOT / document).parent.joinpath(target).is_file())

    def test_foundations_link_stereo_cloth_lookdev_and_render3d_guides_once(self):
        foundations = self.skill.partition('\n## 3D document foundations\n')[2].partition('\n## ')[0]
        links = local_links(foundations)
        for guide in ('references/camera3d-stereo-contracts.md', 'references/cloth-pattern-contracts.md',
                      'references/pbr-material-presets.md', 'references/lookdev-procedural-textures.md',
                      'references/lookdev-hdri.md', 'references/render3d-archives.md',
                      'references/render3d-verification.md'):
            with self.subTest(guide=guide):
                self.assertEqual(links.count(guide), 1)


if __name__ == '__main__':
    unittest.main()
