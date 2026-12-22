"""Diagnostic checks, including team inference weights, signed phase errors and reloaded exports."""
from pipeline import *
def write(name,rows):
    with (RESULTS/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def exercise():
    rows=[]
    for i in (1,2,3):
        ref,_=read_scene(BASE/f'data/ROIs/ROI_{i}_complex.mat')
        for v in (-.8,.8):
            x=apply_phase_error(ref,[v],axis=0)
            for method in ('Off','PhaseGradient','PhaseGradNet','RAFnet','RAFnet-new','MinEntropy'):
                start=time.perf_counter();y,coeff=refocus(x,method)
                row=metrics(method,y,ref,time.perf_counter()-start)
                print(i,v,method,round(coeff[0],4),round(row['amplitude_nrmse'],4),flush=True)
                rows.append(dict(roi=i,injected=v,estimated=coeff[0],**row))
    write('signed_focus.csv',rows)
    ref,_=read_scene(BASE/'data/ROIs/ROI_3_complex.mat')
    tests=[]
    manifest=BASE/'data/group_focus/manifest.csv'
    if not manifest.is_file():
        from rebuild_focus import rebuild
        rebuild()
    for r in csv.DictReader(manifest.open()):
        if r['scene_id']!='sim_phase_ROI_3_complex':continue
        x=loadmat(BASE/r['input_path'])['input_defocus']
        for method in ('Off','RAFnet-new','MinEntropy','PhaseGradNet'):
            start=time.perf_counter();y,c=refocus(x,method)
            row=metrics(method,y,ref,time.perf_counter()-start)
            tests.append(dict(id=r['sample_id'],injected=r['alpha2'],estimated=c[0],**row))
    write('roi3_focus.csv',tests)
    seq=[]
    for name in ('rd_demo','ROI_1','ROI_2','ROI_3'):
        ref,_=read_scene(RESULTS/'rd_demo.mat' if name=='rd_demo' else BASE/f'data/ROIs/{name}_complex.mat')
        for side in ('SVA','MaskCNN','Fusion','NoRSVA'):
            zs,stats,coeff=process(ref,.8,'MinEntropy',side)
            payload=export(ref,zs,stats,coeff,dict(scene=name,side=side,injected=.8,focus='MinEntropy',step=1))
            with zipfile.ZipFile(io.BytesIO(payload)) as f:
                assert not f.testzip()
                for q in ('focus','input','output'):Image.open(io.BytesIO(f.read(q+'.png'))).verify()
                assert json.loads(f.read('parameters.json'))['scene']==name
                assert len(list(csv.DictReader(io.StringIO(f.read('metrics.csv').decode()))))==3
                assert np.array_equal(loadmat(io.BytesIO(f.read('images.mat')))['output_complex'],zs[-1])
            seq.append(dict(scene=name,method=side,alpha_est=coeff[0],nrmse_defocus=stats[0]['amplitude_nrmse'],
                            nrmse_focus=stats[1]['amplitude_nrmse'],nrmse_output=stats[2]['amplitude_nrmse'],
                            focus_seconds=stats[1]['seconds'],side_seconds=stats[2]['seconds'],export_verified=1))
    write('integrated.csv',seq)
    for test in [np.zeros((512,512),complex),np.ones((512,512)),np.ones((512,513),complex),np.full((512,512),np.nan+1j)]:
        try:check(test)
        except ValueError:continue
        raise RuntimeError('invalid input accepted')
    print('16 chains OK; 4 invalid inputs rejected')

if __name__=='__main__': exercise()
