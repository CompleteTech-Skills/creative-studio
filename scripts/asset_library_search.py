"""Disposable offline search over verified exact asset-library references."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile

from asset_library import AssetLibrary
from rig_errors import RigError

_KIND = 'hatch-asset-search-index'


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def _hash(value):
    return hashlib.sha256(_canonical(value).encode('utf-8')).hexdigest()


def _words(value):
    return re.findall(r'[\w-]+', value.casefold())


def _version_key(value):
    return tuple(int(part) for part in value.split('.'))


class SearchIndex:
    """A disposable SQLite FTS projection; the library remains authoritative."""
    def __init__(self, library: AssetLibrary, path):
        self.library = library
        self.path = Path(path).absolute()
        library_root = library.root.resolve()
        index_path = self.path.resolve()
        if index_path == library_root or library_root in index_path.parents:
            raise RigError('LIBRARY_SEARCH_INDEX', 'Search index must be outside authoritative library storage.')

    def rebuild(self, references=None):
        all_references = references is None
        refs = self.library.list_references() if references is None else list(references)
        rows = []
        seen = set()
        for ref in refs:
            key = (ref['id'], ref['version'], ref['sha256'])
            if key in seen:
                continue
            seen.add(key)
            manifest = self.library.resolve(ref)
            annotations = self.library.annotations(ref)
            rows.append({'ref': ref, 'manifest': manifest, 'annotations': annotations})
        rows.sort(key=lambda x: (x['ref']['id'], _version_key(x['ref']['version']), x['ref']['sha256']))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix='asset-search-', dir=self.path.parent)
        os.close(fd)
        try:
            with sqlite3.connect(temporary) as db:
                db.execute('PRAGMA journal_mode=DELETE')
                db.execute('CREATE TABLE settings (kind TEXT NOT NULL, schema_version INTEGER NOT NULL, all_references INTEGER NOT NULL)')
                db.execute('INSERT INTO settings VALUES (?, 1, ?)', (_KIND, int(all_references)))
                db.execute('CREATE TABLE records (rowid INTEGER PRIMARY KEY, document TEXT NOT NULL)')
                db.execute('CREATE VIRTUAL TABLE search_fts USING fts5(name, description, category, keywords, tags, license, allowed_uses, formats, capabilities, tokenize="unicode61 remove_diacritics 2")')
                for row in rows:
                    manifest, annotations = row['manifest'], row['annotations']
                    meta = manifest['metadata']
                    formats = [item['format'] for item in manifest['files']]
                    record_id = db.execute('INSERT INTO records(document) VALUES (?)',
                                           (_canonical(row),)).lastrowid
                    db.execute('INSERT INTO search_fts(rowid,name,description,category,keywords,tags,license,allowed_uses,formats,capabilities) VALUES (?,?,?,?,?,?,?,?,?,?)',
                               (record_id, manifest['identity']['name'], meta['description'], meta['category'],
                                ' '.join(meta['keywords']), ' '.join(annotations['tags']), meta['license'],
                                ' '.join(meta['allowed_uses']), ' '.join(formats), ' '.join(meta['capabilities'])))
                db.commit()
            with open(temporary, 'rb') as stream:
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
        finally:
            if os.path.exists(temporary): os.unlink(temporary)
        return len(rows)

    def _load(self):
        index_uri = self.path.as_uri() + '?mode=ro'
        try:
            with sqlite3.connect(index_uri, uri=True) as db:
                setting = db.execute('SELECT kind,schema_version,all_references FROM settings').fetchone()
                if (not setting or setting[0] != _KIND or setting[1] != 1 or
                        setting[2] not in (0, 1)):
                    raise ValueError('invalid index settings')
                rows = [json.loads(document) for (document,) in db.execute('SELECT document FROM records ORDER BY rowid')]
                return rows, bool(setting[2])
        except (OSError, ValueError, sqlite3.Error, TypeError, IndexError):
            raise RigError('LIBRARY_SEARCH_INDEX', 'Search index is missing or invalid; rebuild it.') from None

    def _fts_rows(self, terms):
        if not terms:
            return None
        expression = ' AND '.join('"' + term.replace('"', '""') + '"' for term in terms)
        index_uri = self.path.as_uri() + '?mode=ro'
        try:
            with sqlite3.connect(index_uri, uri=True) as db:
                return {rowid for (rowid,) in db.execute('SELECT rowid FROM search_fts WHERE search_fts MATCH ?', (expression,))}
        except sqlite3.Error:
            raise RigError('LIBRARY_SEARCH_INDEX', 'Search index is missing or invalid; rebuild it.') from None

    def search(self, query='', filters=None, limit=20, cursor=None):
        if not isinstance(query, str) or (filters is not None and not isinstance(filters, dict)):
            raise RigError('LIBRARY_SEARCH_QUERY', 'Query must be text and filters must be an object.')
        filters = filters or {}
        allowed_filters = {'category', 'allowed_use', 'format', 'required_capability', 'capability', 'tag', 'tags'}
        if set(filters) - allowed_filters:
            raise RigError('LIBRARY_SEARCH_QUERY', 'Unsupported search filter.')
        if type(limit) is not int or not 1 <= limit <= 100:
            raise RigError('LIBRARY_SEARCH_QUERY', 'Limit must be between 1 and 100.')
        rows, all_references = self._load()
        if all_references:
            current = self.library.list_references()
            indexed = sorted((row['ref'] for row in rows),
                             key=lambda ref: (ref['id'], _version_key(ref['version']), ref['sha256']))
            if current != indexed:
                raise RigError('LIBRARY_SEARCH_STALE', 'The indexed library selection changed; rebuild the search index.')
        selection_hash = _hash(rows)
        query_hash = _hash({'query': query, 'filters': filters})
        start = 0
        if cursor:
            try:
                payload = json.loads(base64.urlsafe_b64decode(cursor + '=' * (-len(cursor) % 4)))
            except Exception:
                raise RigError('LIBRARY_SEARCH_CURSOR', 'Continuation cursor is invalid.') from None
            if (not isinstance(payload, dict) or payload.get('selection') != selection_hash or
                    payload.get('query') != query_hash):
                raise RigError('LIBRARY_SEARCH_CURSOR', 'Selection, metadata or query changed; restart search.')
            start = payload.get('offset', -1)
            if type(start) is not int or start < 0:
                raise RigError('LIBRARY_SEARCH_CURSOR', 'Continuation cursor is invalid.')
        terms = _words(query)
        fts_rows = self._fts_rows(terms)
        results = []
        for row_index, row in enumerate(rows, 1):
            ref, manifest, ann = row['ref'], row['manifest'], row['annotations']
            # Check every selected exact version before using the FTS candidate
            # set, so a changed or incomplete nonmatch cannot hide stale data.
            current = self.library.resolve(ref)
            current_ann = self.library.annotations(ref)
            if current != manifest or current_ann != ann:
                raise RigError('LIBRARY_SEARCH_STALE', 'Indexed metadata changed; rebuild the search index.')
            if fts_rows is not None and row_index not in fts_rows:
                continue
            meta = manifest['metadata']
            files = manifest['files']
            field_values = {'name': manifest['identity']['name'], 'description': meta['description'],
                            'category': meta['category'], 'keywords': ' '.join(meta['keywords']),
                            'tags': ' '.join(ann['tags']), 'license': meta['license'],
                            'allowed_uses': ' '.join(meta['allowed_uses']),
                            'format': ' '.join(f['format'] for f in files),
                            'capabilities': ' '.join(meta['capabilities'])}
            if not self._matches(filters, manifest, ann, files):
                continue
            matched = [field for field, value in field_values.items() if terms and all(t in _words(str(value)) for t in terms)]
            if terms and not matched: continue
            score = len(matched) * 10
            results.append({'id': ref['id'], 'version': ref['version'], 'sha256': ref['sha256'],
                            'reference': ref, 'name': manifest['identity']['name'],
                            'matched_fields': matched, 'rank_reason': ('lexical match in ' + ', '.join(matched) if matched else 'filters only'),
                            'score': score})
        results.sort(key=lambda x: (-x['score'], x['reference']['id'], tuple(-part for part in _version_key(x['version'])), x['reference']['sha256']))
        page = results[start:start + limit]
        next_cursor = None
        if start + limit < len(results):
            body = _canonical({'selection': selection_hash, 'query': query_hash, 'offset': start + limit}).encode()
            next_cursor = base64.urlsafe_b64encode(body).decode().rstrip('=')
        return {'results': page, 'next_cursor': next_cursor}

    @staticmethod
    def _matches(filters, manifest, ann, files):
        meta = manifest['metadata']
        checks = {'category': meta['category'], 'allowed_use': meta['allowed_uses'], 'format': manifest['compatibility']['formats'],
                  'required_capability': meta['capabilities'], 'capability': meta['capabilities'],
                  'tag': ann['tags'], 'tags': ann['tags']}
        for key, actual in checks.items():
            wanted = filters.get(key)
            if wanted is None: continue
            values = [wanted] if isinstance(wanted, str) else wanted
            if (not isinstance(values, list) or not values or
                    any(not isinstance(value, str) or not value for value in values)):
                raise RigError('LIBRARY_SEARCH_QUERY', 'Filter values must be text or a nonempty list.')
            if key == 'category':
                if actual not in values: return False
            elif not set(values).issubset(set(actual)): return False
        return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', required=True)
    parser.add_argument('--index', required=True)
    sub = parser.add_subparsers(dest='command', required=True)
    rebuild = sub.add_parser('rebuild')
    rebuild.add_argument('--reference', action='append', default=[],
                         help='Exact reference as id@version:manifest-sha256; repeat to bound the index')
    find = sub.add_parser('search')
    find.add_argument('query', nargs='?')
    find.add_argument('--limit', type=int, default=20)
    find.add_argument('--cursor')
    find.add_argument('--category')
    find.add_argument('--allowed-use', action='append', default=[])
    find.add_argument('--format', dest='asset_format', action='append', default=[])
    find.add_argument('--capability', action='append', default=[])
    find.add_argument('--tag', action='append', default=[])
    args = parser.parse_args(argv)
    index = SearchIndex(AssetLibrary(args.library), args.index)
    if args.command == 'rebuild':
        references = None
        if args.reference:
            references = []
            for value in args.reference:
                identity_version, separator, digest = value.rpartition(':')
                identity, at, version = identity_version.rpartition('@')
                if not separator or not at or not identity or not version:
                    parser.error('--reference must use id@version:manifest-sha256')
                references.append({'id': identity, 'version': version, 'sha256': digest})
        result = {'indexed': index.rebuild(references)}
    else:
        filters = {}
        if args.category: filters['category'] = args.category
        if args.allowed_use: filters['allowed_use'] = args.allowed_use
        if args.asset_format: filters['format'] = args.asset_format
        if args.capability: filters['required_capability'] = args.capability
        if args.tag: filters['tag'] = args.tag
        result = index.search(args.query or '', filters=filters, limit=args.limit, cursor=args.cursor)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
