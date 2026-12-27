"""Hash-bound Blender OCIO configuration; scene-linear shading is unchanged.

White balance is a view transform, never a rewrite of source lights/materials.
The pinned Blender backend performs its own OCIO transform exactly once.
"""
from contextlib import contextmanager
from copy import deepcopy
import math
from lookdev_contracts import content_hash
from rig_errors import require, finite_json, RigError


def configuration(*, view='AgX', exposure=0., temperature_kelvin=6500., tint=10., output='srgb-png'):
    result={'schema_version':1,'working_space':'linear-srgb','view':view,'exposure_stops':exposure,
            'temperature_kelvin':temperature_kelvin,'tint':tint,'output':output}
    _validate_content(result)
    result['sha256']=content_hash(result)
    return validate_configuration(result)


def _validate_content(value):
    finite_json(value)
    require(type(value['schema_version']) is int and value['schema_version']==1 and value['working_space']=='linear-srgb',
            'LOOKDEV_COLOR','Unsupported color configuration.')
    require(value['view'] in ('Standard','AgX','Filmic'),'LOOKDEV_COLOR','Unsupported OCIO view; query backend availability.')
    for key,low,high in [('exposure_stops',-32,32),('temperature_kelvin',1800,100000),('tint',-500,500)]:
        number=value[key]
        require(type(number) in (int,float) and low<=number<=high and math.isfinite(number),
                'LOOKDEV_COLOR','Invalid '+key)
    require(value['output'] in ('srgb-png','scene-linear-exr'),'LOOKDEV_COLOR','Unsupported output encoding.')


def validate_configuration(value):
    require(isinstance(value,dict) and set(value)=={'schema_version','working_space','view','exposure_stops',
            'temperature_kelvin','tint','output','sha256'},'LOOKDEV_COLOR','Invalid color configuration fields.')
    _validate_content(value)
    require(value['sha256']==content_hash({k:v for k,v in value.items() if k!='sha256'}),
            'LOOKDEV_COLOR_HASH','Color configuration changed.')
    return deepcopy(value)


def apply_configuration(scene, value):
    """Apply shared native color settings and return their receipt."""
    with configured_color(scene, value) as receipt:
        return receipt


@contextmanager
def configured_color(scene, value):
    """Configure actual Blender OCIO and file encoding, rejecting unknown views.

    EXR remains scene-linear: display exposure/white balance/view metadata is
    retained in the scene but is not baked into the HDR payload by Blender.
    Restore the original scene settings if the native assignments or the
    caller's dependent setup raises.
    """
    value=validate_configuration(value)
    settings=scene.view_settings
    require(hasattr(settings,'use_white_balance') and hasattr(settings,'white_balance_temperature') and hasattr(settings,'white_balance_tint'),
            'LOOKDEV_COLOR_BACKEND','Backend lacks explicit view white balance; require pinned Blender4.5.')
    for name,requested in [('exposure',value['exposure_stops']),('white_balance_temperature',value['temperature_kelvin']),('white_balance_tint',value['tint'])]:
        prop=settings.bl_rna.properties[name]
        require(prop.hard_min<=requested<=prop.hard_max,'LOOKDEV_COLOR_BACKEND','Color setting exceeds actual backend bounds.')
    display = scene.display_settings
    image = scene.render.image_settings
    # Device and format determine which dependent enum values can be restored.
    properties = [
        (display, ('display_device',)),
        (settings, ('view_transform', 'look', 'exposure', 'gamma', 'use_curve_mapping',
                    'use_white_balance', 'white_balance_temperature', 'white_balance_tint')),
        (image, ('color_management', 'file_format', 'color_depth', 'color_mode', 'exr_codec')),
    ]
    if hasattr(settings, 'use_hdr_view'):
        properties.append((settings, ('use_hdr_view',)))
    previous = [(owner, name, getattr(owner, name))
                for owner, names in properties for name in names]
    hash_property = 'hatch_color_sha256'
    previous_hash = scene.get(hash_property)
    try:
        try:
            display.display_device = 'sRGB'
            settings.view_transform = value['view']
            settings.look = 'None'
        except (TypeError, ValueError) as exc:
            raise RigError('LOOKDEV_COLOR_BACKEND', 'Requested OCIO view/look unavailable.') from exc
        settings.exposure = value['exposure_stops']
        settings.gamma = 1.
        settings.use_curve_mapping = False
        if hasattr(settings, 'use_hdr_view'):
            settings.use_hdr_view = False
        settings.use_white_balance = True
        settings.white_balance_temperature = value['temperature_kelvin']
        settings.white_balance_tint = value['tint']
        image.color_management = 'FOLLOW_SCENE'
        linear = value['output'] == 'scene-linear-exr'
        image.file_format = 'OPEN_EXR' if linear else 'PNG'
        image.color_depth = '32' if linear else '16'
        if linear:
            image.exr_codec = 'ZIP'
        image.color_mode = 'RGBA'
        scene[hash_property] = value['sha256']
        yield {'configuration_sha256': value['sha256'], 'view': settings.view_transform,
               'output_encoding': value['output'], 'display_transform_baked': not linear}
    except Exception:
        for owner, name, original in previous:
            if getattr(owner, name) != original:
                setattr(owner, name, original)
        if scene.get(hash_property) != previous_hash:
            if previous_hash is None:
                del scene[hash_property]
            else:
                scene[hash_property] = previous_hash
        raise


def refresh_state_color(base, result, *, digest_locked):
    """Rebuild only frozen OCIO settings, leaving plain look properties alone."""
    original = base.get('color')
    if not isinstance(original, dict):
        return
    if "sha256" not in original and not {"working_space", "exposure_stops"} <= original.keys():
        return
    validate_configuration(original)
    edited = result['color']
    require(isinstance(edited, dict) and edited.keys() == original.keys() and
            edited['sha256'] == original['sha256'], 'LOOKDEV_COLOR', 'Cannot replace color metadata.')
    _validate_content(edited)
    result['color'] = configuration(view=edited['view'], exposure=edited['exposure_stops'],
                                    temperature_kelvin=edited['temperature_kelvin'],
                                    tint=edited['tint'], output=edited['output'])
    if digest_locked:
        require(result['color']['sha256'] == original['sha256'], 'LOOKDEV_CONTINUITY_LOCK',
                'Color edit violates the configuration digest lock.')
