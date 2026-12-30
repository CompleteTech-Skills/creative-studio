"""Pure geometric sampling for camera3d path documents.

Parameter is uniform over spans, not physical distance. Open paths clamp fractions
and closed paths wrap, with 1 identifying the seam at 0. Linear knots are control
points; Bezier spans use four consecutive controls with three controls per span.
Catmull-Rom spans interpolate every authored point, duplicating open endpoint
neighbors and using cyclic neighbors when closed. Repeated points are valid;
zero-speed samples have no tangent or curvature. No orientation or rendering is
performed. Arc length uses bounded adaptive Simpson integration and inversion.
A closed Bezier path repeats its first endpoint as its final endpoint; its cubic
spans then meet at the seam. Repeated controls may produce undefined derivatives
at isolated points.
"""
from __future__ import annotations
import math
from collections.abc import Mapping


def _vec(v):
    if not isinstance(v,(list,tuple)) or len(v)!=3: raise ValueError('camera3d rail control points must be 3-vectors')
    q=tuple(float(x) for x in v)
    if not all(math.isfinite(x) for x in q): raise ValueError('camera3d rail control points must be finite')
    return q

def _add(a,b): return tuple(x+y for x,y in zip(a,b))
def _sub(a,b): return tuple(x-y for x,y in zip(a,b))
def _mul(a,s): return tuple(x*s for x in a)
def _norm(a): return math.sqrt(sum(x*x for x in a))
def _cross(a,b): return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])

class RailSampler:
    """Immutable sampler for linear, cubic Bezier, and uniform Catmull-Rom paths."""
    def __init__(self,path,*,tolerance=1e-8,max_depth=18):
        if not isinstance(path,Mapping): raise ValueError('camera3d rail path must be a mapping')
        self.kind=path.get('interpolation'); self.closed=path.get('closed'); raw=path.get('control_points_m')
        if self.kind not in ('linear','bezier','catmull-rom') or not isinstance(self.closed,bool): raise ValueError('camera3d rail needs interpolation and closed fields')
        if not isinstance(raw,(list,tuple)) or len(raw)<2: raise ValueError('camera3d rail requires at least two control points')
        self.points=tuple(_vec(p) for p in raw)
        if self.kind=='bezier' and (len(self.points)-1)%3: raise ValueError('camera3d Bezier path needs 3n+1 control points')
        if self.closed and self.kind=='bezier' and self.points[0]!=self.points[-1]:
            raise ValueError('camera3d closed Bezier path must repeat its first endpoint')
        if isinstance(tolerance,bool) or not isinstance(tolerance,(int,float)) or not math.isfinite(tolerance) or tolerance<=0: raise ValueError('camera3d rail tolerance must be finite and positive')
        if isinstance(max_depth,bool) or not isinstance(max_depth,int) or not 0<=max_depth<=30: raise ValueError('camera3d rail max_depth must be in 0..30')
        self.tolerance=float(tolerance); self.max_depth=max_depth
        self.spans=(len(self.points) if self.closed else len(self.points)-1) if self.kind!='bezier' else (len(self.points)-1)//3
        per_span_budget=max(64,1_000_000//self.spans)
        self._span_lengths=tuple(self._integrate(i,0.,1.,max_evaluations=per_span_budget) for i in range(self.spans))
        self.length=math.fsum(self._span_lengths)

    def _controls(self,i):
        n=len(self.points)
        if self.kind=='bezier': return self.points[3*i:3*i+4]
        if self.kind=='linear': return self.points[i%n],self.points[(i+1)%n]
        p1,p2=self.points[i%n],self.points[(i+1)%n]
        p0=self.points[(i-1)%n] if self.closed or i>0 else p1
        p3=self.points[(i+2)%n] if self.closed or i+2<n else p2
        return p0,p1,p2,p3

    def _eval(self,i,t):
        c=self._controls(i)
        if self.kind=='linear': return _add(c[0],_mul(_sub(c[1],c[0]),t)),_sub(c[1],c[0]),(0.,0.,0.)
        if self.kind=='bezier':
            p0,p1,p2,p3=c; u=1-t
            p=tuple(u**3*p0[j]+3*u*u*t*p1[j]+3*u*t*t*p2[j]+t**3*p3[j] for j in range(3))
            d=tuple(3*u*u*(p1[j]-p0[j])+6*u*t*(p2[j]-p1[j])+3*t*t*(p3[j]-p2[j]) for j in range(3))
            dd=tuple(6*u*(p2[j]-2*p1[j]+p0[j])+6*t*(p3[j]-2*p2[j]+p1[j]) for j in range(3))
            return p,d,dd
        p0,p1,p2,p3=c
        p=tuple(.5*(2*p1[j]+(-p0[j]+p2[j])*t+(2*p0[j]-5*p1[j]+4*p2[j]-p3[j])*t*t+(-p0[j]+3*p1[j]-3*p2[j]+p3[j])*t**3) for j in range(3))
        d=tuple(.5*((-p0[j]+p2[j])+2*(2*p0[j]-5*p1[j]+4*p2[j]-p3[j])*t+3*(-p0[j]+3*p1[j]-3*p2[j]+p3[j])*t*t) for j in range(3))
        dd=tuple(2*p0[j]-5*p1[j]+4*p2[j]-p3[j]+3*(-p0[j]+3*p1[j]-3*p2[j]+p3[j])*t for j in range(3))
        return p,d,dd

    def _integrate(self,i,a,b,*,max_evaluations=16_384):
        evaluations=0
        def speed(t):
            nonlocal evaluations
            evaluations+=1
            if evaluations>max_evaluations: raise ValueError('camera3d rail integration evaluation budget exhausted')
            return _norm(self._eval(i,t)[1])
        fa,fb=speed(a),speed(b); m=(a+b)/2; fm=speed(m); whole=(b-a)*(fa+4*fm+fb)/6
        def rec(x,y,fx,fm0,fy,est,depth,budget):
            mid=(x+y)/2; lm=(x+mid)/2; rm=(mid+y)/2; fl=speed(lm); fr=speed(rm)
            left=(mid-x)*(fx+4*fl+fm0)/6; right=(y-mid)*(fm0+4*fr+fy)/6; delta=left+right-est
            if abs(delta)<=15*budget: return left+right+delta/15
            if depth>=self.max_depth: raise ValueError('camera3d rail integration tolerance budget exhausted')
            return rec(x,mid,fx,fl,fm0,left,depth+1,budget/2)+rec(mid,y,fm0,fr,fy,right,depth+1,budget/2)
        return rec(a,b,fa,fm,fb,whole,0,self.tolerance/max(1,self.spans))

    def sample(self,fraction,*,mode='parameter',max_iterations=48):
        if isinstance(fraction,bool) or not isinstance(fraction,(int,float)) or not math.isfinite(fraction): raise ValueError('camera3d rail fraction must be finite')
        if mode not in ('parameter','distance'): raise ValueError('camera3d rail mode must be parameter or distance')
        if isinstance(max_iterations,bool) or not isinstance(max_iterations,int) or not 1<=max_iterations<=64: raise ValueError('camera3d rail inversion budget exhausted')
        q=float(fraction); q=q%1. if self.closed else min(1.,max(0.,q))
        if mode=='parameter':
            x=q*self.spans; i=min(self.spans-1,int(x)); t=1. if q==1 else x-i
        elif self.length==0: i,t=0,0.
        else:
            target=q*self.length; accum=0.; i=self.spans-1
            for j,L in enumerate(self._span_lengths):
                if target<=accum+L or j==self.spans-1: i=j; break
                accum+=L
            local=max(0.,min(self._span_lengths[i],target-accum))
            if local<=0: t=0.
            elif local>=self._span_lengths[i]: t=1.
            else:
                lo,hi=0.,1.
                for _ in range(max_iterations):
                    mid=(lo+hi)/2; part=self._integrate(i,0.,mid,max_evaluations=max(64,1_000_000//(max_iterations+1)))
                    if abs(part-local)<=self.tolerance: lo=hi=mid; break
                    if part<local: lo=mid
                    else: hi=mid
                else: raise ValueError('camera3d rail inversion tolerance budget exhausted')
                t=(lo+hi)/2
        pos,d,dd=self._eval(i,t); speed=_norm(d)
        tangent=None if speed<=1e-14 else _mul(d,1/speed)
        curvature=None if speed<=1e-14 else _norm(_cross(d,dd))/(speed**3)
        traveled=math.fsum(self._span_lengths[:i])+self._integrate(i,0.,t,max_evaluations=max(64,1_000_000//(max_iterations+1)))
        return {'position':list(pos),'tangent':None if tangent is None else list(tangent),'length':traveled,'curvature':curvature,'fraction':q}
