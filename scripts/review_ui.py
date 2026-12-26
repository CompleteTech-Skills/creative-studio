"""Build an offline, artifact-bound review workspace outside the mutable run."""
import json
from pathlib import Path
import shutil


def build_decomposition_review(root, destination):
    """The same offline, bound-receipt review desk for reverse character work."""
    from decomposition_review import build_review as build_decomposition
    return build_decomposition(root, destination)


def build_review(root, data, destination, *, onion_skin=False):
    import hatch
    from export_assets import export_assets
    out = hatch._destination(root, destination)
    from puppet2d_onionskin import _staged_text, check_output, write_with_profile_states
    check_output(out, onion_skin=onion_skin)
    template = hatch.review_template(root, data)
    if out.exists():
        raise ValueError('review destination must be new; rebuild after artifact changes')
    profile = hatch.load_profile(root / 'profile.json')
    profile['export']['formats'] = ['frames', 'browser']
    export_assets(root / 'frames', out, profile)
    evidence = []
    paths = [(root / 'references/canonical-base.png', 'Canonical identity'), (root / 'qa/contact-sheet.png', 'Extracted frames, in state and frame order')]
    paths += [(hatch.resolve_ref(root, r['copied_path'], data.get('original_root')), r.get('role', 'identity') + ': ' + r.get('note', 'Required original reference')) for r in hatch.read(root / 'pet_request.json').get('references', [])]
    paths += [(root / j['output_path'], j['id'] + ' / source strip / ' + hatch.source_origin(j)) for j in data['jobs'] if j['id'] != 'base']
    (out / 'evidence').mkdir()
    for index, (source, label) in enumerate(paths):
        target = out / 'evidence' / (str(index) + source.suffix)
        shutil.copy2(source, target)
        evidence.append({'path': target.relative_to(out).as_posix(), 'name': label, 'sha256': hatch.digest(source)})
    hatch.atomic(out / 'review-template.json', template)
    hatch.atomic(out / 'identity.json', hatch.read(root / 'pet_request.json').get('identity', {}))
    style = hatch.style_provenance(root, data)
    hatch.atomic(out / 'style-provenance.json', style)
    shell = (Path(__file__).parents[1] / 'assets/review.html').read_text(encoding='utf-8')
    base_payload = {
        'template': template, 'evidence': evidence,
        'state_guidance': {state['id']: {'purpose': state['purpose'],
            'generation': state['generation'], 'playback': state.get('playback', {}),
            'durations': state['durations']} for state in profile['states']},
        'identity': hatch.read(root / 'pet_request.json').get('identity', {}),
        'style': style,
        'origins': {j['id']: hatch.source_origin(j) for j in data['jobs']}}

    def render_html(skin=None):
        skins = {} if skin is None else {'onion_skin': skin}
        payload = json.dumps({**skins, **base_payload}).replace('<', '\\u003c')
        return shell.replace('__REVIEW_DATA__', payload)

    if onion_skin:
        write_with_profile_states(out / 'review.html', render_html, root / 'frames', profile,
                                  out / 'onion-skin', fresh_desk=out)
    else:
        with _staged_text(out / 'review.html', render_html()) as publish_html:
            publish_html()
    return {'review_ui': str(out / 'review.html'), 'receipt_template': str(out / 'review-template.json'),
            'accepted': False, 'instructions': 'Inspect evidence, fill each dimension and warning note, download JSON and submit through hatch.py review.'}
