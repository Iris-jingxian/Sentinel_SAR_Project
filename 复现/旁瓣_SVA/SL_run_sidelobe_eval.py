"""Reproducible CPU reference experiment, not a trained model.
Synthetic data: oversampled separable rectangular-spectrum sinc PSF,
no noise, coherent superposition. Real ROI: diagnostic only unless an
isolated target and a justified fixed first-null gate are supplied.
"""
from pathlib import Path
import argparse
import csv
import json
import platform
import time
import numpy as np
import scipy
from scipy.io import savemat
from scipy.ndimage import maximum_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from SL_cpu_sidelobe_infer import CPUModel, load_complex, sha256

N=512
FLOOR=1e-12 # numeric reporting floor, -240 dB
K=(4,4)
SPAN=48
ROOT=Path(__file__).resolve().parent


def db20(a):
    return 20*np.log10(np.maximum(a,FLOOR))


def sva2d(x, step=(1,1), order=(1,0)):
    x=np.asarray(x,dtype=np.complex128)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Expected finite 2D input.")
    if len(step)!=2 or any(int(k)!=k or k<1 for k in step) or sorted(order)!=[0,1]:
        raise ValueError("Invalid integer shift or axis order.")
    y=x.copy()
    for axis in order:
        k=int(step[axis])
        a=np.moveaxis(y,axis,0)
        if a.shape[0]<=2*k:
            raise ValueError("Image too small for SVA shift.")
        b=a.copy()
        z=a[k:-k]
        s=a[:-2*k]+a[2*k:]
        den=np.abs(s)**2
        w=np.divide(-np.real(s.conj()*z),den,out=np.zeros_like(den),where=den>0)
        b[k:-k]=z+np.clip(w,0,.5)*s
        y=np.moveaxis(b,0,axis)
    return y


def psf(center, k=K, amp=1., phase=0.):
    coords=np.arange(N,dtype=np.float64)
    return (amp*np.exp(1j*phase) *
            np.sinc((coords-center[0])/k[0])[:,None] *
            np.sinc((coords-center[1])/k[1])[None,:])


def timed_sva(x,step):
    t=time.perf_counter()
    y=sva2d(x,step)
    return y,time.perf_counter()-t


def measure(z,lo,hi):
    # gate is inclusive, zero-based in this local profile
    a=np.abs(z)
    if not (0<lo<=hi<len(a)-1):
        raise ValueError("Main gate must have side samples on both sides.")
    j=int(lo+np.argmax(a[lo:hi+1]))
    peak=a[j]
    if peak<=0:
        return dict(pslr_db=np.nan,islr_db=np.nan,width_3db_px=np.nan,peak_index=np.nan)
    side=np.r_[a[:lo],a[hi+1:]]
    main=a[lo:hi+1]
    t=peak/np.sqrt(2)
    l=np.flatnonzero(a[:j]<t)
    r=np.flatnonzero(a[j+1:]<t)
    width=np.nan
    if l.size and r.size:
        l=int(l[-1]); r=int(j+1+r[0])
        xl=l+(t-a[l])/(a[l+1]-a[l])
        xr=r-1+(t-a[r-1])/(a[r]-a[r-1])
        if xl>=lo-1 and xr<=hi+1:
            width=xr-xl
    return dict(pslr_db=float(db20(side.max()/peak)),
                islr_db=float(10*np.log10(max(np.sum(side**2)/np.sum(main**2),FLOOR**2))),
                width_3db_px=float(width),peak_index=j)


def phase_error(a,b):
    if abs(a)<=0 or abs(b)<=0:
        return np.nan
    return float(np.angle(a*np.conj(b),deg=True))


def profile(z,rc,span,d):
    r,c=rc
    if d==0:
        return z[r-span:r+span+1,c]
    return z[r,c-span:c+span+1]


def metrics(methods,rc,gates,span,row_axis="azimuth",spacing=(np.nan,np.nan)):
    x=methods["Original"]
    if any(not span<=i<n-span for i,n in zip(rc,x.shape)):
        raise ValueError("Truncated reference window.")
    ref=abs(x[rc])
    if ref<=0:
        raise ValueError("Reference pixel must be nonzero.")
    rows=[]
    for d,axis in enumerate((row_axis,"range" if row_axis=="azimuth" else "azimuth")):
        lo,hi=[int(v-(rc[d]-span)) for v in gates[d]]
        base=measure(profile(x,rc,span,d),lo,hi)
        for name,z in methods.items():
            m=measure(profile(z,rc,span,d),lo,hi)
            width=m["width_3db_px"]; bw=base["width_3db_px"]
            rows.append(dict(method=name,axis=axis,pslr_db=m["pslr_db"],islr_db=m["islr_db"],
                width_3db_px=width,width_3db_m=width*spacing[d],
                width_change_pct=100*(width/bw-1) if bw>0 else np.nan,
                reference_pixel_amp_change_db=float(db20(abs(z[rc])/ref)),
                reference_pixel_phase_error_deg=phase_error(z[rc],x[rc]),
                profile_peak_offset_px=m["peak_index"]-span))
    return rows


def csv_write(path,rows):
    if not rows:
        raise ValueError("Empty result.")
    with open(path,"w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k:("NA" if isinstance(v,(float,np.floating)) and not np.isfinite(v) else v)
                        for k,v in row.items()})


def plot_images(methods,path,rc=None,half=40,clim=(-45,0),row_axis="azimuth"):
    ref=np.abs(methods["Original"]).max()
    fig,axs=plt.subplots(1,len(methods),figsize=(4*len(methods)+.6,4.4),squeeze=False,layout="constrained")
    for ax,(name,z) in zip(axs[0],methods.items()):
        a=db20(np.abs(z)/ref)
        if rc is not None:
            r,c=rc
            a=a[r-half:r+half+1,c-half:c+half+1]
            ext=(-half-.5,half+.5,half+.5,-half-.5)
        else:
            ext=None
        im=ax.imshow(a,cmap="gray",vmin=clim[0],vmax=clim[1],extent=ext)
        ax.set(title=name,xlabel=("Range" if row_axis=="azimuth" else "Azimuth")+" (px)",ylabel=row_axis.capitalize()+" (px)")
    fig.colorbar(im,ax=axs.ravel().tolist(),shrink=.8,label="dB relative to input peak")
    fig.savefig(path,dpi=160)
    plt.close(fig)


def plot_profiles(methods,rc,gates,path,span=SPAN,row_axis="azimuth"):
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    ref=np.abs(methods["Original"][rc])
    for d,ax in enumerate(axs):
        for name,z in methods.items():
            ax.plot(np.arange(-span,span+1),np.maximum(db20(np.abs(profile(z,rc,span,d))/ref),-85),label=name)
        ax.axvspan(gates[d][0]-rc[d],gates[d][1]-rc[d],alpha=.09,label="Fixed main gate")
        ax.axhline(-3,ls="--",lw=.8,label="-3 dB reference")
        ax.set(title=(row_axis if d==0 else ("range" if row_axis=="azimuth" else "azimuth")).capitalize(),
               xlabel="Offset (px)",ylabel="Amplitude (dB)",ylim=(-85,3),xlim=(-span,span))
        ax.grid(alpha=.25); ax.legend(fontsize=8)
    fig.savefig(path,dpi=170)
    plt.close(fig)


def peaks(a,threshold,valid):
    mask=(a==maximum_filter(a,size=3,mode="constant",cval=-np.inf)) & (a>=threshold)&valid
    return np.argwhere(mask)


def weak_metrics(x,methods,strong,weak,amp,phi,levels,axis,separation):
    # Truth-defined target centers and main support; exact sampled amplitudes.
    # Local peak detection is a separate check from amplitude at truth pixel.
    # False peaks: NEW 3x3 maxima >= -35 dB relative to unit strong truth,
    # outside both first-null boxes, unmatched within Chebyshev distance 1
    # of an original peak. Counts are threshold-dependent, not universal.
    rr,cc=np.ogrid[:N,:N]
    valid=np.ones(x.shape,bool)
    valid[:8]=False; valid[-8:]=False; valid[:,:8]=False; valid[:,-8:]=False
    for p in (strong,weak):
        valid &= ~((abs(rr-p[0])<=K[0]) & (abs(cc-p[1])<=K[1]))
    threshold=10**(-35/20)
    base=peaks(np.abs(x),threshold,valid)
    true=amp*np.exp(1j*phi)
    rows=[]
    for name,z in methods.items():
        a=np.abs(z)
        localmax=maximum_filter(a,size=3,mode="constant",cval=-np.inf)
        r,c=weak
        box=a[r-1:r+2,c-1:c+2]
        detected=bool(np.any((box==localmax[r-1:r+2,c-1:c+2]) & (box>=max(threshold,amp/2))))
        found=peaks(a,threshold,valid)
        new=sum(not np.any(np.max(np.abs(base-p),axis=1)<=1) for p in found) if len(base) else len(found)
        error=float(db20(a[weak]/amp))
        phase=phase_error(z[weak],true)
        rows.append(dict(method=name,axis=axis,weak_truth_db=levels,separation_px=separation,
                         weak_phase_deg=float(np.rad2deg(phi)),detected=int(detected),
                         weak_center_error_db=error,weak_center_phase_error_deg=phase,
                         amplitude_within_3db=int(abs(error)<=3),
                         detection_and_amp_pass=int(detected and abs(error)<=3),
                         strong_center_error_db=float(db20(a[strong])),
                         off_target_peaks=len(found),new_off_target_peaks=int(new)))
    return rows


def weak_sweep(out,model=None):
    strong=(256,256)
    strong_img=psf(strong)
    rows=[]; sample=None
    levels_list=[-15,-20,-25,-30]
    for d in (0,1):
        for sep in (6,10,14):
            for level in levels_list:
                for phi in (0,np.pi/2,np.pi):
                    weak=list(strong); weak[d]+=sep; weak=tuple(weak)
                    amp=10**(level/20)
                    x=strong_img+psf(weak,amp=amp,phase=phi)
                    y,_=timed_sva(x,K)
                    methods={"Original":x,"SVA":y}
                    if model is not None:
                        methods["Network"]=model.predict(x)[0]
                    rows+=weak_metrics(x,methods,strong,weak,amp,phi,level,
                                       ("azimuth","range")[d],sep)
                    if d==1 and sep==6 and level==-20 and phi==0:
                        sample=(methods,weak)
    csv_write(out/"weak_target_cases.csv",rows)
    summary=[]
    for name in dict.fromkeys(r["method"] for r in rows):
        r=[a for a in rows if a["method"]==name]
        summary.append(dict(method=name,cases=len(r),detected=sum(a["detected"] for a in r),
            amplitude_within_3db=sum(a["amplitude_within_3db"] for a in r),
            detected_and_amp_pass=sum(a["detection_and_amp_pass"] for a in r),
            median_abs_amplitude_error_db=float(np.median([abs(a["weak_center_error_db"]) for a in r])),
            cases_with_new_peaks=sum(a["new_off_target_peaks"]>0 for a in r),
            new_off_target_peaks=sum(a["new_off_target_peaks"] for a in r)))
    csv_write(out/"weak_target_summary.csv",summary)
    methods,weak=sample
    fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
    for name,z in methods.items():
        ax.plot(np.arange(-24,25),np.maximum(db20(np.abs(z[256,232:281])),-60),marker=".",ms=3,label=name)
    ax.axvline(0,ls="--",lw=.8,label="Strong truth")
    ax.axvline(weak[1]-256,ls=":",lw=1,label="Weak truth (-20 dB)")
    ax.scatter([weak[1]-256],[-20],marker="x",label="Isolated weak amplitude")
    ax.set(xlabel="Range offset (px)",ylabel="Amplitude (dB, strong truth = 0)",title="Weak target stress case: 6 px / in phase",ylim=(-60,5))
    ax.grid(alpha=.25); ax.legend(fontsize=8)
    fig.savefig(out/"weak_target_profile.png",dpi=170);plt.close(fig)
    plot_images(methods,out/"weak_target_images.png",rc=strong,half=18)
    return summary


def self_test():
    rng=np.random.default_rng(3)
    z=rng.normal(size=(21,27))+1j*rng.normal(size=(21,27))
    y=sva2d(z,(2,3))
    # Objective uses bounded weights including zero, so magnitude never rises.
    assert np.all(np.abs(y)<=np.abs(z)+1e-12)
    assert np.allclose(sva2d(z*np.exp(1j*.72),(2,3)),y*np.exp(1j*.72),atol=1e-12)
    assert np.allclose(sva2d(z*2.3,(2,3)),y*2.3,atol=1e-12)
    assert np.array_equal(sva2d(np.zeros_like(z),(2,3)),np.zeros_like(z))
    impulse=np.zeros((21,27),complex);impulse[10,13]=1j
    assert np.array_equal(sva2d(impulse,(2,3)),impulse)
    # Independent scalar oracle for both passes.
    a=z.copy()
    for d,k in [(1,3),(0,2)]:
        b=a.copy()
        for r in range(a.shape[0]):
            for c in range(a.shape[1]):
                p=[r,c]
                if not k<=p[d]<a.shape[d]-k: continue
                q=p.copy();q[d]-=k; s=a[tuple(q)]
                q=p.copy();q[d]+=k; s+=a[tuple(q)]
                t=a[r,c]; w=0 if abs(s)==0 else min(.5,max(0,-(s.conjugate()*t).real/abs(s)**2))
                b[r,c]=t+w*s
        a=b
    assert np.max(np.abs(y-a))<1e-12
    return ["magnitude_nonincrease","global_phase_equivariance","scale_equivariance","zero_input","isolated_impulse","scalar_oracle"]


def make_methods(x,step,model,sva_mat=None):
    if sva_mat:
        y=load_complex(sva_mat,"sva_complex")
        original=load_complex(sva_mat,"original_complex")
        if y.shape!=x.shape or not np.allclose(original,x,rtol=1e-9,atol=1e-10):
            raise ValueError("External SVA MAT does not match the exact input.")
        elapsed=None
    else:
        y,elapsed=timed_sva(x,step)
    methods={"Original":x,"SVA":y}
    times={"SVA":elapsed}
    if model is not None:
        methods["Network"],times["Network"]=model.predict(x)
    return methods,times


def run_sim(out,model=None):
    out.mkdir(parents=True,exist_ok=True)
    center=(255.25,256.35)
    x=psf(center,phase=.7)
    rc=tuple(int(a) for a in np.unravel_index(np.argmax(abs(x)),x.shape))
    gates=[(int(np.ceil(a-k)),int(np.floor(a+k))) for a,k in zip(center,K)]
    methods,times=make_methods(x,K,model)
    rows=metrics(methods,rc,gates,SPAN)
    csv_write(out/"single_point_metrics.csv",rows)
    plot_images(methods,out/"single_point_images.png",rc=rc)
    plot_profiles(methods,rc,gates,out/"single_point_profiles.png")
    variables={k.lower()+"_complex":v for k,v in methods.items()}
    savemat(out/"single_point.mat",{**variables,"sva_step":K,"row_axis":"azimuth","center_zero_based":center,"gate_zero_based":gates},do_compression=True)
    summary=weak_sweep(out,model)
    info={"source":"synthetic ideal sinc PSF; not Sentinel-1 or paper reproduction","shape":[N,N],"step":K,"center_zero_based":center,
          "point_zero_based":rc,"gate_zero_based_inclusive":gates,"profile_half_span":SPAN,"row_axis":"azimuth",
          "numeric_floor_db":-240,"sva_implementation":"Python complex joint-weight separable columns then rows",
          "matlab_execution":"not run by Python driver","network":model.provenance() if model else "NOT_RUN: no trained model supplied",
          "timings_s_single_run":times,"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,
          "self_tests":self_test(),"weak_threshold_db":-35,"weak_amplitude_tolerance_db":3}
    (out/"run_metadata.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    print("Single point metrics:",rows)
    print("Weak sweep summary:",summary)


def run_roi(args,model):
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    x=load_complex(args.roi,args.var)
    if x.shape!=(512,512):
        raise ValueError("Expected exact 512x512 ROI. Crop explicitly in original sampling grid.")
    if np.max(abs(x))<=0: raise ValueError("All-zero ROI")
    methods,times=make_methods(x,args.step,model,args.sva_mat)
    plot_images(methods,out/"roi_comparison.png",row_axis=args.row_axis)
    if args.point is not None:
        if args.gate is None: raise ValueError("--gate required with --point.")
        rc=tuple(args.point); gates=[args.gate[:2],args.gate[2:]]
        if any(not lo<=v<=hi for v,(lo,hi) in zip(rc,gates)):
            raise ValueError("Point must lie inside gate.")
        rows=metrics(methods,rc,gates,args.span,args.row_axis,args.spacing)
        csv_write(out/"roi_point_metrics.csv",rows)
        plot_profiles(methods,rc,gates,out/"roi_point_profiles.png",args.span,args.row_axis)
    else:
        rows=None
    # Whole-scene diagnostics only: not PSLR/ISLR or ground-truth weak fidelity.
    a=np.abs(x); peak=a.max(); valid=a>=peak*10**(-20/20)
    s=[]
    for name,z in methods.items():
        m=valid & (abs(z)>0)
        angle=np.angle(z[m]*x[m].conj(),deg=True)
        s.append(dict(method=name,amplitude_nrmse=float(np.linalg.norm(abs(z)-a)/np.linalg.norm(a)),
                      energy_ratio_db=float(10*np.log10(max(np.sum(abs(z)**2)/np.sum(a**2),FLOOR**2))),
                      phase_rms_deg_on_nonzero_bright_pixels=float(np.sqrt(np.mean(angle**2))) if angle.size else np.nan,
                      bright_pixel_count=int(valid.sum()),phase_valid_count=int(m.sum())))
    csv_write(out/"roi_diagnostics.csv",s)
    savemat(out/"roi_results.mat",{k.lower()+"_complex":v for k,v in methods.items()},do_compression=True)
    info={"source":str(args.roi),"input_sha256":sha256(args.roi),"variable":args.var,"shape":[512,512],
          "step":list(args.step),"step_warning":"Integer shift must be justified by bandwidth/PSF; already weighted SLC may not satisfy SVA assumptions.",
          "row_axis":args.row_axis,"point_zero_based":args.point,"gate_zero_based_inclusive":args.gate,
          "point_metrics_status":"user-specified isolated point; verify validity" if rows else "NOT_RUN: no verified isolated point and gate",
          "network":model.provenance() if model else "NOT_RUN: no trained model supplied",
          "external_sva_mat":str(args.sva_mat) if args.sva_mat else None,
          "external_sva_sha256":sha256(args.sva_mat) if args.sva_mat else None,"timings_s_single_run":times}
    (out/"run_metadata.json").write_text(json.dumps(info,indent=2),encoding="utf-8")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--roi",type=Path,help="Omit for synthetic experiment")
    ap.add_argument("--var",default="roi_complex")
    ap.add_argument("--step",type=int,nargs=2,metavar=("ROW","COL"))
    ap.add_argument("--row-axis",choices=["azimuth","range"],default="azimuth")
    ap.add_argument("--point",type=int,nargs=2,metavar=("ROW","COL"),help="0-based verified isolated point")
    ap.add_argument("--gate",type=int,nargs=4,metavar=("RLO","RHI","CLO","CHI"),help="0-based inclusive main gates")
    ap.add_argument("--span",type=int,default=48)
    ap.add_argument("--spacing",type=float,nargs=2,default=[np.nan,np.nan])
    ap.add_argument("--sva-mat",type=Path,help="Optional exact-input MATLAB SVA output, ROI mode")
    ap.add_argument("--weights",type=Path,help="Trusted trained TorchScript or checkpoint with adapter")
    ap.add_argument("--adapter",type=Path)
    ap.add_argument("--out",type=Path)
    args=ap.parse_args()
    if args.roi and args.step is None: ap.error("ROI requires explicit --step ROW COL.")
    if not args.roi and any(v is not None for v in [args.sva_mat,args.step,args.point,args.gate]):
        ap.error("These options apply to ROI only; simulation parameters are fixed.")
    if args.adapter and not args.weights: ap.error("--adapter requires --weights")
    if args.span<2: ap.error("--span must be >=2")
    if args.gate and not args.point: ap.error("--gate requires --point")
    if args.out is None:
        args.out=ROOT/"输出"/("roi_local" if args.roi else "simulation")
    # Avoid stale output masquerading as current evidence.
    if args.out.exists() and any(args.out.iterdir()):
        ap.error("Output directory is not empty; choose a new --out directory.")
    model=CPUModel(args.weights,args.adapter) if args.weights else None
    if args.roi: run_roi(args,model)
    else: run_sim(args.out,model)

if __name__=="__main__":
    main()
