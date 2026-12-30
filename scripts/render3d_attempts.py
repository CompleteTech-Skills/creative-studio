"""Transactional local persistence for Render3D job and frame attempts.

This module records scheduling decisions only. It does not launch a renderer,
reclaim a live worker, reserve resources, or publish artifacts.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
import threading

from render3d_contracts import Render3DError, object_hash, require, validate


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def _error(message, category='invalid-input'):
    return Render3DError(category, message)


class Render3DAttemptStore:
    """SQLite store whose each state change commits as one immediate transaction."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path, timeout=30, isolation_level=None,
                                          check_same_thread=False)
        self.connection.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self.connection.execute('PRAGMA foreign_keys=ON')
        self.connection.execute('PRAGMA journal_mode=WAL')
        self.connection.execute('PRAGMA synchronous=FULL')
        self.connection.executescript('''
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                request_json TEXT NOT NULL,
                request_sha256 TEXT NOT NULL,
                snapshot_sha256 TEXT NOT NULL,
                destination_owner TEXT NOT NULL,
                submitted_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                max_attempts INTEGER NOT NULL,
                cancellation_requested INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS frames (
                job_id TEXT NOT NULL REFERENCES jobs(id),
                frame_index INTEGER NOT NULL,
                frame_json TEXT NOT NULL,
                cache_key TEXT NOT NULL,
                state TEXT NOT NULL CHECK(state IN ('queued','active','completed','failed','cancelled')),
                attempt INTEGER NOT NULL DEFAULT 0,
                worker TEXT,
                heartbeat_at TEXT,
                evidence_json TEXT,
                error TEXT,
                PRIMARY KEY(job_id, frame_index)
            );
            CREATE INDEX IF NOT EXISTS frames_claim_order
                ON frames(job_id, state, frame_index);
        ''')

    def close(self):
        with self._lock:
            self.connection.close()

    @contextmanager
    def _transaction(self):
        with self._lock:
            self.connection.execute('BEGIN IMMEDIATE')
            try:
                yield self.connection
                self.connection.commit()
            except BaseException:
                self.connection.rollback()
                raise

    def submit(self, request, frames, now):
        request = validate(deepcopy(request), 'RenderRequest')
        require(isinstance(frames, (list, tuple)) and frames,
                'invalid-input', 'Submission needs a nonempty sequence of validated frames.')
        checked = [validate(deepcopy(frame), 'FrameSpec') for frame in frames]
        span = request['frame_range']
        expected = list(range(span['start'], span['end']))
        require([frame['index'] for frame in checked] == expected,
                'invalid-input', 'Submitted frames must uniquely cover the exact request range in order.')
        settings_sha = object_hash(request['settings'])
        for frame in checked:
            require(frame['project'] == request['project'] and frame['scene'] == request['scene']
                    and frame['shot'] == request['shot'] and frame['camera'] == request['camera']
                    and frame['snapshot_sha256'] == request['snapshot']['sha256']
                    and frame['settings_sha256'] == settings_sha
                    and frame['destination'] == request['destination']['path']
                    and frame['output'] == request['settings']['output'],
                    'stale-cache', 'Frame does not belong to the exact submitted request.')
        request_hash = object_hash(request)
        job_id = request['id']
        with self._transaction() as db:
            try:
                db.execute('INSERT INTO jobs(id,request_json,request_sha256,snapshot_sha256,destination_owner,submitted_at,updated_at,max_attempts) VALUES(?,?,?,?,?,?,?,?)',
                           (job_id, _json(request), request_hash, request['snapshot']['sha256'],
                            request['destination']['owner_token'], now, now, request['max_attempts']))
                db.executemany('INSERT INTO frames(job_id,frame_index,frame_json,cache_key,state) VALUES(?,?,?,?,?)',
                               [(job_id, f['index'], _json(f), f['cache_key'], 'queued') for f in checked])
            except sqlite3.IntegrityError:
                raise _error('Job or frame records already exist.') from None
        return job_id

    def _job(self, job_id):
        row = self.connection.execute('SELECT * FROM jobs WHERE id=?', (job_id,)).fetchone()
        require(row is not None, 'invalid-input', 'Unknown render job.')
        return row

    def _frame(self, job_id, frame_index):
        row = self.connection.execute('SELECT * FROM frames WHERE job_id=? AND frame_index=?',
                                      (job_id, frame_index)).fetchone()
        require(row is not None, 'invalid-input', 'Unknown frame in render job.')
        return row

    def claim(self, job_id, worker, now):
        require(isinstance(worker, str) and worker, 'invalid-input', 'Worker identity is required.')
        with self._transaction() as db:
            job = self._job(job_id)
            if job['cancellation_requested']:
                return None
            row = db.execute("SELECT * FROM frames WHERE job_id=? AND state='queued' AND attempt < ? ORDER BY frame_index LIMIT 1",
                             (job_id, job['max_attempts'])).fetchone()
            if row is None:
                return None
            attempt = row['attempt'] + 1
            db.execute("UPDATE frames SET state='active',attempt=?,worker=?,heartbeat_at=?,error=NULL WHERE job_id=? AND frame_index=? AND state='queued'",
                       (attempt, worker, now, job_id, row['frame_index']))
            db.execute('UPDATE jobs SET updated_at=? WHERE id=?', (now, job_id))
            return dict(job=job_id, frame=row['frame_index'], frame_spec=json.loads(row['frame_json']),
                        cache_key=row['cache_key'], worker=worker, owner_token=job['destination_owner'], attempt=attempt)

    def _active(self, job_id, frame_index, owner_token, attempt):
        job = self._job(job_id)
        row = self._frame(job_id, frame_index)
        require(owner_token == job['destination_owner'] and row['state'] == 'active'
                and type(attempt) is int and attempt == row['attempt'],
                'ownership', 'Transition does not match the current destination owner and frame attempt.')
        return job, row

    def heartbeat(self, job_id, frame_index, owner_token, attempt, at):
        with self._transaction() as db:
            self._active(job_id, frame_index, owner_token, attempt)
            db.execute('UPDATE frames SET heartbeat_at=? WHERE job_id=? AND frame_index=?',
                       (at, job_id, frame_index))
            db.execute('UPDATE jobs SET updated_at=? WHERE id=?', (at, job_id))

    def fail(self, job_id, frame_index, owner_token, attempt, *, reason, at):
        require(isinstance(reason, str) and reason, 'invalid-input', 'Failure reason is required.')
        with self._transaction() as db:
            job, row = self._active(job_id, frame_index, owner_token, attempt)
            state = 'queued' if row['attempt'] < job['max_attempts'] and not job['cancellation_requested'] else 'failed'
            db.execute('UPDATE frames SET state=?,worker=NULL,heartbeat_at=NULL,error=? WHERE job_id=? AND frame_index=?',
                       (state, reason[:2048], job_id, frame_index))
            db.execute('UPDATE jobs SET updated_at=? WHERE id=?', (at, job_id))

    def complete(self, job_id, frame_index, owner_token, attempt, *, evidence, at):
        require(isinstance(evidence, dict), 'verification-failed', 'Verified output evidence is required.')
        proof = deepcopy(evidence)
        require(set(('path', 'sha256', 'bytes', 'verification')) <= set(proof),
                'verification-failed', 'Output evidence is incomplete.')
        verification = proof['verification']
        require(isinstance(proof['path'], str) and proof['path'] and
                isinstance(proof['sha256'], str) and len(proof['sha256']) == 64 and
                all(ch in '0123456789abcdef' for ch in proof['sha256']) and
                type(proof['bytes']) is int and proof['bytes'] >= 0 and
                isinstance(verification, dict) and verification.get('status') == 'passed',
                'verification-failed', 'Successful work needs verified output evidence.')
        validate(verification, 'Verification')
        require(verification['evidence'] == {key: proof[key] for key in ('path', 'sha256', 'bytes')},
                'verification-failed', 'Verification evidence must identify the recorded output bytes.')
        with self._transaction() as db:
            job, row = self._active(job_id, frame_index, owner_token, attempt)
            frame = json.loads(row['frame_json'])
            require(proof['path'].startswith(frame['destination'].rstrip('/') + '/') or
                    proof['path'] == frame['destination'],
                    'ownership', 'Output evidence is outside the request destination.')
            db.execute("UPDATE frames SET state='completed',worker=NULL,heartbeat_at=NULL,evidence_json=?,error=NULL WHERE job_id=? AND frame_index=?",
                       (_json(proof), job_id, frame_index))
            db.execute('UPDATE jobs SET updated_at=? WHERE id=?', (at, job_id))

    def cancel(self, job_id, at):
        with self._transaction() as db:
            self._job(job_id)
            db.execute('UPDATE jobs SET cancellation_requested=1,updated_at=? WHERE id=?', (at, job_id))
            # Pending work is terminally cancelled; verified completed rows are untouched.
            db.execute("UPDATE frames SET state='cancelled',worker=NULL,heartbeat_at=NULL WHERE job_id=? AND state IN ('queued','active')",
                       (job_id,))

    def _records(self, job_id):
        self._job(job_id)
        return self.connection.execute('SELECT * FROM frames WHERE job_id=? ORDER BY frame_index', (job_id,)).fetchall()

    def get_frames(self, job_id):
        with self._lock:
            return [dict(index=r['frame_index'], frame_spec=json.loads(r['frame_json']), cache_key=r['cache_key'],
                         state=r['state'], attempt=r['attempt'], worker=r['worker'], heartbeat_at=r['heartbeat_at'],
                         evidence=json.loads(r['evidence_json']) if r['evidence_json'] else None, error=r['error'])
                    for r in self._records(job_id)]

    def get_job(self, job_id):
        with self._lock:
            job = self._job(job_id)
            rows = self._records(job_id)
            counts = dict(requested=len(rows), queued=0, active=0, completed=0, failed=0)
            for row in rows:
                key = row['state'] if row['state'] in counts else 'failed'
                if key != 'requested':
                    counts[key] += 1
            if job['cancellation_requested']:
                state = 'cancelled'
            elif counts['queued'] or counts['active']:
                state = 'running' if counts['active'] else 'queued'
            elif counts['completed'] and counts['failed']:
                state = 'partial'
            elif counts['failed']:
                state = 'failed'
            else:
                # Artifact publication and the manifest are intentionally external.
                state = 'running'
            active = next((row for row in rows if row['state'] == 'active'), None)
            document = dict(schema_version=1, kind='render3d-job', id=job['id'],
                request_sha256=job['request_sha256'], snapshot_sha256=job['snapshot_sha256'], backend=None,
                destination_owner=job['destination_owner'], submitted_at=job['submitted_at'], updated_at=job['updated_at'],
                worker=active['worker'] if active else None, heartbeat_at=active['heartbeat_at'] if active else None,
                attempt=max((r['attempt'] for r in rows), default=0), counts=counts, state=state,
                cancellation_requested=bool(job['cancellation_requested']), manifest=None, error=None)
            return validate(document, 'RenderJob')
