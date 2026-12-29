"""Regenerate with SimpleITK 2.5.8 and itk-core/itk-numerics 5.4.8."""
import json
from pathlib import Path
import numpy as np
import SimpleITK as s
import itk

cases = []
def vector(xs):
    v = itk.OptimizerParameters[itk.D](len(xs))
    for i,x in enumerate(xs):
        v[i] = x
    return v

def case(name, d, p, f, factory, native=False):
    spline = name.endswith('Spline')
    def run(params, points):
        t = factory()
        if native:
            t.SetFixedParameters(vector(f))
            t.SetParameters(vector(params))
            if spline:
                t.ComputeWMatrix()
        else:
            t.SetFixedParameters(f)
            t.SetParameters(params)
        return np.array([list(t.TransformPoint(list(x))) for x in points])
    x = np.array([[.2,.3,.1],[1.2,-.4,1.5],[-1.2,.65,.9],[.6,1.15,-.3]])[:,:d]
    y = run(p,x)
    weights = np.cos(np.arange(y.size)).reshape(y.shape)
    def grad(a, fun):
        h = 1.e-5
        return [float(np.sum(weights*(fun(a+h*v)-fun(a-h*v)))/(2*h))
                for v in np.eye(a.size).reshape((-1,)+a.shape)]
    desc = dict(parameters=p, fixed_parameters=f)
    if spline:
        desc.update(dimension=d)
    cases.append(dict(description={name:desc}, x=x.flatten().tolist(), y=y.flatten().tolist(),
                      weights=weights.flatten().tolist(), dp=grad(np.array(p),lambda z:run(z,x)),
                      dx=grad(x,lambda z:run(p,z))))
    if spline:
        np.testing.assert_allclose(run(p,np.reshape(p,(-1,d))).flatten(),f,atol=1.e-7)
for d in [2,3]:
    c = [2.,-1.,.5][:d]
    case('Scale',d,[1.3,.7,-1.][:d],c,lambda:s.ScaleTransform(d))
    case('ScaleLogarithmic',d,[.3,-.4,.1][:d],c,itk.ScaleLogarithmicTransform[itk.D,d].New,True)
    case('CenteredAffine',d,(np.eye(d)+.03*np.arange(d*d).reshape(d,d)).flatten().tolist()+c+c,c,itk.CenteredAffineTransform[itk.D,d].New,True)
    a = np.array([[0.,0.,0.],[2.,0.,0.],[0.,2.,0.],[2.,2.,1.],[.4,.9,2.],[1.4,.6,.8]])[:,:d].flatten()
    for kind in ['ThinPlateSpline','VolumeSpline','ElasticBodySpline']:
        case(kind,d,a.tolist(),(a+.2*np.cos(np.arange(a.size))).tolist(),getattr(itk,kind+'KernelTransform')[itk.D,d].New,True)
case('CenteredRigid2D',2,[.3,2.,-1.,.3,.6],[0.,0.],itk.CenteredRigid2DTransform[itk.D].New,True)
for order in [0.,1.]:
    case('CenteredEuler3D',3,[.3,-.1,.4]+c+[.2,-.7,.1],c+[order],itk.CenteredEuler3DTransform[itk.D].New,True)
case('Similarity2D',2,[1.2,.4,-.2,.7],c[:2],s.Similarity2DTransform)
q = [.1,-.2,.3,1.,-.5,.25]
case('Similarity3D',3,q+[1.3],c,s.Similarity3DTransform)
case('ScaleSkewVersor3D',3,q+[1.1,.8,.9,.04,.12,-.14,.22,-.11,.19],c,s.ScaleSkewVersor3DTransform)
Path(__file__).with_name('itk.json').write_text(json.dumps(cases,indent=2)+'\n')
