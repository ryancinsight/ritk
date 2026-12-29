"""Regenerate independent fixed-to-moving transforms with itk-elastix 0.25.4."""
import itk, numpy as np, json, pathlib, importlib.metadata
itk.MultiThreaderBase.SetGlobalDefaultNumberOfThreads(1)
n = 32
c = (n-1)/2
x = np.indices((n,n,n), dtype=float)[::-1].reshape(3,-1) - c
blobs = [(-6,3,-5,3,100),(5,-6,2,3,85),(4,6,6,2,110),(-4,-4,5,2.5,75),(6,2,-5,2,60)]
def phantom(p):
    signal = sum(a*np.exp(-np.sum((p-np.array([[i],[j],[k]]))**2,axis=0)/(2*s*s)) for i,j,k,s,a in blobs)
    return itk.image_from_array(signal.reshape((n,)*3).astype(np.float32))
fixed = phantom(x)
results = {}
for kind in ("TranslationTransform","AffineTransform"):
    a = np.eye(3) if kind.startswith("Translation") else np.array([[1.02,.04,0],[-.03,.99,.02],[0,.01,1.01]])
    t = np.array([1.5,-1.,.75])
    moving = phantom(np.linalg.solve(a,x-t[:,None]))
    opts = dict(Registration='MultiResolutionRegistration',Transform=kind,Optimizer='QuasiNewtonLBFGS',
                Metric='AdvancedMattesMutualInformation',Interpolator='LinearInterpolator',
                ResampleInterpolator='FinalLinearInterpolator',Resampler='DefaultResampler',
                NumberOfResolutions='1',ImagePyramidSchedule='1 1 1',NumberOfHistogramBins='32',
                MaximumNumberOfIterations='100',LBFGSUpdateAccuracy='5',ImageSampler='Full',
                AutomaticScalesEstimation='true',AutomaticTransformInitialization='false',
                NewSamplesEveryIteration='false',WriteResultImage='false')
    po = itk.ParameterObject.New()
    po.AddParameterMap({k:v.split() for k,v in opts.items()})
    folder = pathlib.Path(kind)
    folder.mkdir(exist_ok=True)
    _,out = itk.elastix_registration_method(fixed,moving,parameter_object=po,number_of_threads=1,
                    output_directory=str(folder),log_to_file=True,log_to_console=False)
    m=out.GetParameterMap(0)
    results[kind] = dict(version=importlib.metadata.version("itk-elastix"),config=opts,
                    truth=a.ravel().tolist()+list(t),parameters=list(map(float,m["TransformParameters"])),
                    center=list(m["CenterOfRotationPoint"]) if "CenterOfRotationPoint" in m else [])
    print(json.dumps(results[kind]),flush=True)
pathlib.Path("reference.json").write_text(json.dumps(results,indent=2)+"\n")
