"""Versioned, offline request contract for future OpenUSD exporters.

Validation describes a request only; it does not establish exporter support.
"""

USD_EXPORT_SPEC_SCHEMA = {
    '$schema': 'https://json-schema.org/draft/2020-12/schema',
    'title': 'usd-export-spec',
    'type': 'object',
    'additionalProperties': False,
    'required': ['schema_version', 'kind', 'format', 'upAxis', 'metersPerUnit', 'material_mode'],
    'properties': {
        'schema_version': {'type': 'integer', 'const': 1},
        'kind': {'const': 'usd-export-spec'},
        'format': {'enum': ['usda', 'usdc', 'usdz']},
        'upAxis': {'const': 'Y'},
        'metersPerUnit': {'type': 'number', 'const': 1.0},
        'material_mode': {'const': 'UsdPreviewSurface'},
        'include_skel': {'type': 'boolean'},
        'include_camera': {'type': 'boolean'},
        'include_lights': {'type': 'boolean'},
    },
}


def validate_usd_export_spec(value):
    """Raise ValueError for a request outside the closed v1 contract."""
    from jsonschema import Draft202012Validator

    error = next(Draft202012Validator(USD_EXPORT_SPEC_SCHEMA).iter_errors(value), None)
    if error is not None:
        raise ValueError(error.message)
