"""Optional authenticated loopback API; paths and work budgets stay local and bounded."""
from __future__ import annotations
import hmac
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import threading
from urllib.parse import urlsplit
import uuid
from rig_errors import RigError,decode_json,require,safe_path,sha256,slug


MAX_TOKEN_CHARACTERS=4096
CONTINUITY_CAPABILITIES_PATH = 'v1/continuity/capabilities'
CONTINUITY_ADMIT_PATH = 'v1/continuity/admit'
CONTINUITY_INPUT_MESSAGE = 'Invalid continuity admission request.'


class RigServer(ThreadingHTTPServer):
    daemon_threads=True
    def __init__(self,root,intake,*,port=0,token=None,workers=2,continuity=None):
        self.root=Path(root).resolve();self.root.mkdir(parents=True,exist_ok=True)
        self.intake=Path(intake).resolve();require(self.intake.is_dir(),'RIG_API_INTAKE','Intake must be an existing directory.')
        self.continuity = continuity
        self.continuity_root = None
        if continuity is not None:
            from continuity_capabilities import Admission
            require(isinstance(continuity, Admission), 'RIG_API_CONTINUITY',
                    'Use a trusted configured Admission instance.')
            require(continuity.root.is_dir() and continuity.root.is_relative_to(self.root),
                    'RIG_API_CONTINUITY_ROOT', 'Continuity project must remain inside the server root.')
            self.continuity_root = continuity.root
        self.token=secrets.token_urlsafe(32) if token is None else token
        require(isinstance(self.token,str) and 24<=len(self.token)<=MAX_TOKEN_CHARACTERS
                and all(0x21<=ord(character)<=0x7e for character in self.token),
                'RIG_API_TOKEN','Use a printable ASCII token of 24–4096 characters without whitespace.')
        require(1<=workers<=4,'RIG_API_WORKERS','Use 1–4 bounded workers.');self.budget=threading.BoundedSemaphore(workers)
        super().__init__(('127.0.0.1',port),RigHandler)


class RigHandler(BaseHTTPRequestHandler):
    server_version='HatchRig/1'
    def setup(self):
        super().setup();self.connection.settimeout(10)
    def log_message(self,*args):pass
    def _respond(self,code,payload,*,canonical=False):
        if canonical:
            from continuity_contracts import canonical_bytes
            encoded = canonical_bytes(payload)
        else:
            encoded = json.dumps(payload, allow_nan=False).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(encoded)))
        self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(encoded)
    def _body(self, limit=4*1024*1024, *, json_error_message=None):
        require(self.headers.get('Content-Type','').split(';')[0]=='application/json','RIG_API_CONTENT_TYPE','Use application/json.')
        lengths=self.headers.get_all('Content-Length', [])
        require(len(lengths)==1 and lengths[0].isascii() and lengths[0].isdigit()
                and len(lengths[0])<=10,'RIG_API_LENGTH','A single decimal Content-Length is required.')
        require(not self.headers.get_all('Transfer-Encoding') and not self.headers.get_all('Content-Encoding'),
                'RIG_API_ENCODING','Transfer and content encodings are not supported.')
        length=int(lengths[0]);require(0<length<=limit,'RIG_API_BODY','JSON body exceeds the allowed limit.')
        data=self.rfile.read(length)
        require(len(data)==length,'RIG_API_LENGTH','The request body is incomplete.')
        try:
            value = decode_json(data)
            require(isinstance(value, dict), 'RIG_API_BODY', 'Request must be a JSON object.')
        except RigError as exc:
            if json_error_message is None:
                raise
            raise RigError(exc.report['code'], json_error_message) from exc
        return value
    def _root(self,identifier):
        require(identifier==slug(identifier) and len(identifier)<=128,'RIG_API_ID','Invalid job identifier.')
        root=safe_path(self.server.root,identifier);require(root.is_dir(),'RIG_API_NOT_FOUND','Job does not exist.');return root
    def _run(self):
        fields=self.headers.get_all('Authorization', [])
        authorized=fields[0] if len(fields)==1 else None
        valid_authorization=(isinstance(authorized,str) and len(authorized)<=MAX_TOKEN_CHARACTERS+7
                             and authorized.isascii() and hmac.compare_digest(authorized,'Bearer '+self.server.token))
        if not valid_authorization:
            self._respond(401,dict(ok=False,error=dict(code='RIG_API_AUTH',message='A valid local bearer token is required.')))
            return
        origin=self.headers.get('Origin')
        allowed={f'http://127.0.0.1:{self.server.server_port}',f'http://localhost:{self.server.server_port}'}
        if origin and origin not in allowed:self._respond(403,dict(ok=False,error=dict(code='RIG_API_ORIGIN',message='Cross-origin API calls are refused.')));return
        if not self.server.budget.acquire(blocking=False):self._respond(429,dict(ok=False,error=dict(code='RIG_API_BUSY',message='Worker budget is occupied; retry later.')));return
        path = None
        try:
            route = urlsplit(self.path)
            path = route.path.strip('/')
            result = self._dispatch(route)
            self._respond(200, result, canonical=self.command == 'POST' and path == CONTINUITY_ADMIT_PATH)
        except RigError as exc:
            self.close_connection=True
            code=404 if exc.report['code']=='RIG_API_NOT_FOUND' else 409 if 'STALE' in exc.report['code'] or 'LOCK' in exc.report['code'] else 400
            self._respond(code,dict(ok=False,error=exc.report))
        except Exception as exc:
            self.close_connection=True
            if path in (CONTINUITY_CAPABILITIES_PATH, CONTINUITY_ADMIT_PATH):
                self._respond(500,dict(ok=False,error=RigError('RIG_API_HOST','Continuity service failed.').report))
            elif isinstance(exc,(OSError,ValueError,KeyError,TypeError)):
                self._respond(400,dict(ok=False,error=RigError('RIG_API_INPUT',str(exc)).report))
            else:
                self._respond(500,dict(ok=False,error=RigError('RIG_API_HOST','Service failed.').report))
        finally:self.server.budget.release()
    def _dispatch(self,route=None):
        if route is None:route=urlsplit(self.path)
        require(not route.query,'RIG_API_ROUTE','Queries are not accepted on these JSON endpoints.')
        path = route.path.strip('/')
        parts=path.split('/');require(len(parts)>=2 and parts[0]=='v1','RIG_API_NOT_FOUND','Unknown endpoint.')
        if (self.command, path) in (('GET', CONTINUITY_CAPABILITIES_PATH), ('POST', CONTINUITY_ADMIT_PATH)):
            admission = self.server.continuity
            require(admission is not None, 'RIG_API_CONTINUITY_UNAVAILABLE',
                    'No trusted continuity owner and policy have been configured.')
            body = (self._body(256*1024, json_error_message=CONTINUITY_INPUT_MESSAGE)
                    if self.command == 'POST' else None)
            root = self.server.continuity_root
            require(admission.root == root and root.is_dir() and root.resolve() == root
                    and root.is_relative_to(self.server.root),
                    'RIG_API_CONTINUITY_ROOT', 'Continuity project root binding changed.')
            if self.command == 'GET':
                from continuity_capabilities import discover
                return discover()
            try:
                return admission.run(body)
            except ValueError as exc:
                from continuity_capabilities import CapabilityRefusal
                if isinstance(exc, CapabilityRefusal):
                    raise RigError(exc.code, 'Continuity admission was refused.') from exc
                if isinstance(exc, RigError) or str(exc) in {
                    'CONTINUITY_CAPABILITY_SCHEMA: document does not match its schema',
                    'CONTINUITY_CAPABILITY_SCHEMA: repeated check ID',
                    'CONTINUITY_CAPABILITY_LIMIT: serial checks require positive CPU/memory and concurrency one',
                    'CONTINUITY_CAPABILITY_LIMIT: aggregate CPU/disk reservation exceeds host budget',
                    'CONTINUITY_PATH: expected canonical portable relative path',
                    'CONTINUITY_PATH: unsafe portable path',
                    'CONTINUITY_JSON: invalid JSON value',
                    'CONTINUITY_LIMIT: manifest exceeds 8 MiB',
                }:
                    raise RigError('RIG_API_INPUT', CONTINUITY_INPUT_MESSAGE) from exc
                raise
        from rig_jobs import create_run,status
        from rig_models import load_rig
        from rig_operations import mutate,pose_operation,solve_operation,export_operation
        if self.command=='POST' and parts==['v1','rig-jobs']:
            body=self._body();require(set(body)<={'model','id','scale','fixture','origin','attribution'} and 'model'in body,'RIG_API_SCHEMA','Import fields are model, id, scale, fixture, origin and attribution.')
            model=safe_path(self.server.intake,body['model'],exists=True);identifier=body.get('id','rig-'+uuid.uuid4().hex[:12])
            require(identifier==slug(identifier),'RIG_API_ID','Use a portable job ID.')
            root=safe_path(self.server.root,identifier)
            create_run(model,root,identifier=identifier,scale=body.get('scale',1.),fixture=body.get('fixture',False),
                       origin=body.get('origin','import'),attribution=body.get('attribution','Local API import.'))
            return status(root)
        require(len(parts) in (3,4) and parts[1] in ('rig-jobs','rigs'),'RIG_API_NOT_FOUND','Unknown endpoint.')
        root=self._root(parts[2]);rig=load_rig(root)
        if self.command=='GET' and len(parts)==3:return status(root) if parts[1]=='rig-jobs' else rig.manifest
        if self.command=='GET' and len(parts)==4 and parts[3]=='artifacts':
            return dict(artifacts=[dict(path=p.relative_to(root).as_posix(),bytes=p.stat().st_size,sha256=sha256(p)) for p in sorted(root.rglob('*')) if p.is_file() and not p.is_symlink()])
        body=self._body()
        if self.command=='PATCH' and parts[1]=='rigs' and len(parts)==3:
            return mutate(root,'correct',dict(correction=body,template_source='installed'))
        require(self.command=='POST' and len(parts)==4,'RIG_API_NOT_FOUND','Unsupported route or method.')
        operation=parts[3]
        aliases={'generate':'auto','skin':'weights','test-motion':'test-motion','validate':'validate','analyze':'analyze','state-map':'state-map','animate':'animate','configure':'configure'}
        if operation in aliases:
            if operation=='generate':
                require('template_source' not in body,'RIG_OPERATION_SCHEMA','Template source is selected by the server.')
                body.setdefault('template','humanoid')
                body['template_source']='installed'
            return mutate(root,aliases[operation],body)
        if operation=='pose':return pose_operation(rig,body)
        if operation=='solve-ik':return solve_operation(rig,body)
        if operation=='review':return mutate(root,'review',dict(receipt=body))
        if operation=='retarget':
            require('source'in body,'RIG_API_SCHEMA','Retarget source job ID is required.');body['source']=str(self._root(body['source']));return mutate(root,'retarget',body)
        if operation=='preview':
            from rig_viewer import create_review_ui
            require(set(body)<={'destination'},'RIG_API_SCHEMA','Preview accepts only a relative destination.')
            destination=safe_path(root,body.get('destination','review-ui-r'+str(rig.manifest['revision'])))
            return create_review_ui(rig,destination)
        if operation=='export':
            require(set(body)<={'destination','format','clip','fps'},'RIG_API_SCHEMA','Unexpected export field.')
            require('destination'in body,'RIG_API_SCHEMA','Export destination is required.')
            body['destination']=str(safe_path(root,body['destination']));return export_operation(rig,body)
        raise RigError('RIG_API_NOT_FOUND','Unknown endpoint.')
    do_GET=_run
    do_POST=_run
    do_PATCH=_run


def serve(root,intake,*,port=8766,token=None):
    server=RigServer(root,intake,port=port,token=token)
    print(json.dumps(dict(status='listening',url=f'http://127.0.0.1:{server.server_port}',token=server.token,workers=2)),flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
    return dict(status='stopped')
