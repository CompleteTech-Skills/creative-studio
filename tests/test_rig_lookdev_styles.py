"""Opt-in rendered recipe and OCIO checks using immutable source snapshots."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys,tempfile,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from lookdev_styles import mapping_ids

ROOT=Path(__file__).resolve().parents[1]


def portable_log(output, roots):
    paths = {name for root in roots for path in (root.absolute(), root.resolve())
             if path.parent != path for name in (str(path), path.as_posix(), repr(str(path))[1:-1])}
    for name in sorted(paths, key=len, reverse=True):
        output = output.replace(name, "<local-work-dir>")
    return output


class EvidenceTests(unittest.TestCase):
    def test_portable_log_replaces_nested_roots(self):
        root = ROOT / "private"
        file = root / "snapshot" / "probe.py"
        log = portable_log(f"Saved {file} at {file.as_posix()}", [root, file.parent])
        self.assertNotIn("private", log)
        self.assertEqual(log.count("<local-work-dir>"), 2)
        self.assertEqual(log.count("probe.py"), 2)


def inspect_outputs(root):
    import numpy as np
    from PIL import Image
    report=json.loads((root/'report.json').read_text())
    if set(report['styles'])!=set(mapping_ids()):raise AssertionError('Required style outputs missing.')
    images={}
    for name,entry in report['styles'].items():
        if not entry.get('effective_slot_verified') or not entry.get('linked_instance_preserved'):
            raise AssertionError('Effective slot or source instance isolation was not verified.')
        path=root/(name+'.png')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=entry['png_sha256']:raise AssertionError('Style output changed.')
        images[name]=np.asarray(Image.open(path).convert('RGB'),dtype=float)
        if images[name].std()<2:raise AssertionError('Style output has no rendered scene variation.')
        if entry['execution']['geometry'] in ('flat','flat-solid-glass','folded') and entry['smooth_faces']:
            raise AssertionError('Flat recipe did not affect actual mesh faces.')
    # Same geometry/lighting/camera changes only authored material roughness,
    # grain or coat. Differences must reach actual saved pixel values.
    measured={}
    for a,b in [('clay','porcelain'),('wooden-toy','polymer-clay'),('3d-toy','low-poly-3d'),('frosted-glass','crystal')]:
        mean=float(np.abs(images[a]-images[b]).mean());measured[a+'/'+b]=mean
        if mean<.15:raise AssertionError('Recipe material/geometry did not change image: '+a+'/'+b)
    colors={}
    for name,entry in report['color'].items():
        extension='.exr' if entry['configuration']['output']=='scene-linear-exr' else '.png'
        path=root/('color-'+name+extension)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=entry['file_sha256']:raise AssertionError('Color output changed.')
        if extension=='.png':colors[name]=np.asarray(Image.open(path).convert('RGB'),dtype=float)
    for name in ('agx','warm','exposed'):
        difference=float(np.abs(colors[name]-colors['standard']).mean());measured['standard/'+name]=difference
        if difference<.1:raise AssertionError('OCIO setting has no saved pixel effect: '+name)
    import OpenEXR
    def hdr(name):
        with OpenEXR.File(str(root/name)) as image:
            if image.header()['type']!=OpenEXR.scanlineimage:raise AssertionError('Expected scanline HDR output.')
            pixels=image.channels()['RGBA'].pixels
            if pixels.shape!=(96,96,4) or not np.isfinite(pixels).all():raise AssertionError('Invalid actual HDR samples.')
            return pixels.copy()
    a=hdr('color-linear.exr')
    b=hdr('color-linear-display-changed.exr')
    delta=float(np.max(np.abs(a-b)));measured['HDR_display_transform_delta']=delta
    if delta>1e-6:raise AssertionError('Scene-linear output incorrectly baked display transform.')
    (root/'measured-comparisons.json').write_text(json.dumps(measured,indent=2)+'\n')
    return measured


@unittest.skipUnless(os.environ.get('HATCH_LOOKDEV_STYLE_TEST')=='1','Enable HATCH_LOOKDEV_STYLE_TEST=1 for real pinned Blender recipe/OCIO renders.')
class ActualStyleTests(unittest.TestCase):
    def test_twelve_recipes_and_ocio_change_actual_outputs(self):
        blender=os.environ.get('HATCH_BLENDER');self.assertTrue(blender and Path(blender).is_file())
        retained=os.environ.get('HATCH_LOOKDEV_STYLE_EVIDENCE')
        temporary=None if retained else tempfile.TemporaryDirectory(prefix='lookdev-styles-')
        if temporary:self.addCleanup(temporary.cleanup)
        root=Path(retained or temporary.name).resolve();root.mkdir(parents=True,exist_ok=True)
        snapshot=root/'source';snapshot.mkdir()
        for directory in ('scripts','profiles','styles','tools'):
            shutil.copytree(ROOT/directory,snapshot/directory,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        before={p.relative_to(snapshot).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in snapshot.rglob('*') if p.is_file()}
        (root/'source-manifest.json').write_text(json.dumps(before,sort_keys=True,indent=2))
        output=root/'render'
        runtime = tempfile.TemporaryDirectory(prefix='lookdev-job-')
        self.addCleanup(runtime.cleanup)
        job = Path(runtime.name) / 'job.json'
        job.write_text(json.dumps({'scripts':[str(snapshot/'scripts')],'output':str(output)}))
        env=os.environ.copy()
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        if env.get('HATCH_LOOKDEV_BLENDER_PYTHONPATH'):env['PYTHONPATH']=env['HATCH_LOOKDEV_BLENDER_PYTHONPATH']
        result=subprocess.run([blender,'--background','--factory-startup','--disable-autoexec','--threads','1',
            '--python-use-system-env','--python-exit-code','1','--python',str(snapshot/'tools/lookdev/styles_probe.py'),'--',str(job)],
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env,timeout=300)
        roots = [root, job.parent, ROOT, Path(blender).parent, Path(tempfile.gettempdir()), Path.home()]
        roots.extend(Path(p) for p in env.get('HATCH_LOOKDEV_BLENDER_PYTHONPATH', '').split(os.pathsep) if p)
        log = portable_log(result.stdout, roots)
        (root/'render.log').write_text(log, encoding='utf-8')
        self.assertEqual(result.returncode, 0, log[-8000:])
        # Ignore only Blender's generated bytecode, never mutable source.
        after={p.relative_to(snapshot).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in snapshot.rglob('*')
               if p.is_file() and '__pycache__' not in p.parts}
        self.assertEqual(before,after)
        inspect_outputs(output)
        self.assertFalse((root / "job.json").exists())
        sources = json.loads((output / "report.json").read_text())["sources"]
        for name in ("lookdev_styles.py", "lookdev_color.py", "lookdev_blender.py"):
            self.assertEqual(sources["scripts/" + name], before["scripts/" + name])
        self.assertNotIn(str(root.resolve()), (root / "render.log").read_text(encoding="utf-8"))
        self.assertFalse(list(snapshot.rglob("*.pyc")))
