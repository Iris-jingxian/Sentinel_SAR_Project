from pathlib import Path
import sys,io,tempfile,subprocess
sys.path.insert(0,str(Path(__file__).resolve().parent))
import streamlit as st
import pandas as pd
import numpy as np
BASE=Path(__file__).resolve().parents[1]

st.set_page_config(page_title="哨兵一号影像实验",layout="wide",initial_sidebar_state="auto")
st.markdown("""<style>
.block-container{padding:1.2rem 2.1rem 2rem;max-width:1640px}
[data-testid=stHeader]{background:transparent;height:1px}
[data-testid=stToolbar]{display:none}
[data-testid=stSidebar]{background:#f0f1f2;border-right:1px solid #dedfde}
h1{font-weight:600;font-size:1.6rem;padding-bottom:.3rem}
[data-testid=stMetricValue]{font:1.2rem Consolas,monospace}
[data-testid=stSidebar] [data-testid=stVerticalBlock]{gap:.6rem}
[data-testid=stCaptionContainer]{color:#545a60}
button{border-radius:3px!important}
</style>""",unsafe_allow_html=True)
mode=st.radio("工作模式",["影像对读","运行算法","复核记录"],horizontal=True,label_visibility="collapsed")
final=BASE/'results/final'
if mode=="影像对读":
    import streamlit.components.v1 as components
    components.html((BASE/'影像对读.html').read_text(encoding='utf8'),height=1020,scrolling=True)
    st.stop()
if mode=="复核记录":
    st.title("实验记录")
    sheets={"回波成像与配准":"registration","原始 ROI 位置":"origins","强弱目标":"summary","逐例记录":"cases","实测旁瓣":"scenes","跨语言成像":"cross_vh","三块 ROI 双向剖面":"profiles","噪声实验 96 组":"noise_summary","噪声逐例记录":"noise96"}
    sheet=st.selectbox("实验",list(sheets))
    path=final/(sheets[sheet]+'.csv')
    st.dataframe(pd.read_csv(path),hide_index=True,width='stretch')
    st.download_button("保存数据表",path.read_bytes(),path.name,"text/csv")
    st.caption("old 为原始方案。frozen 将第 19139 脉冲段的整数和小数位移直接应用于其他脉冲段。PointFit 仅用于点目标仿真。")
    st.stop()
import pipeline as p
src=('真实 ROI 2','真实 ROI 1','真实 ROI 3','RD 五点仿真','导入复数 MAT','导入仿真回波','SLC 条带裁剪','真实 Level-0')
focus={'最小熵 · 二次相位':'MinEntropy','不补偿':'Off','相位梯度斜率':'PhaseGradient','RAFnet · 原权重':'RAFnet',
       'RAFnet · 本次复训':'RAFnet-new','PhaseGradNet':'PhaseGradNet','最小熵 · MATLAB':'MATLAB entropy'}
side={'MaskCNN':'MaskCNN','传统 SVA':'SVA','CNN + RSVA 固定阈值':'Fusion','移除 RSVA 特征':'NoRSVA',
      '不抑制':'Off','传统 SVA · MATLAB':'MATLAB SVA','MaskCNN · MATLAB':'MATLAB MaskCNN'}
with st.sidebar:
    st.markdown('#### 实验设置')
    extra_scenes=['回波成像 '+str(i) for i in [10000,19139,28000]]
    scene=st.selectbox('数据来源',list(src[:4])+extra_scenes+list(src[4:]))
    up=None;raw=xml='';regen=False
    if scene in src[4:6]:
        st.caption('变量 roi_complex，512 × 512，行方位列距离。' if scene==src[4] else '变量 echo，2048 × 1024，行距离列方位；仅适用本项目的仿真参数。')
        up=st.file_uploader('MAT v5 / v7',type=['mat'])
    if scene==src[6]:
        tif=st.text_input('VH 或 VV 复数 TIFF 路径')
        xml=st.text_input('同名 annotation XML 路径')
        row=st.number_input('起始行（从 1 开始）',min_value=1,value=1)
        col=st.number_input('起始列（从 1 开始）',min_value=1,value=1)
    if scene==src[-1]:
        st.caption('使用第 19139 条图像脉冲起的连续 2048 条回波。需 MATLAB Engine。')
        where=p.BASE/'data/VH'
        raw=st.text_input('RAW 测量 .dat 路径',str(next(where.rglob('*072e7e.dat'),'')))
        xml=st.text_input('同一条带的 SLC 标注 .xml 路径',str(next(where.rglob('s1a*001.xml'),'')))
    if scene==src[3]:
        regen=st.checkbox('通过 MATLAB 重新成像',value=False)
        st.caption('默认读取预先算好的 RD 结果，勾选后重跑。')
    alpha=st.slider('注入二次相位 α₂',-2.,2.,0.,.1)
    method=focus[st.selectbox('自聚焦',list(focus),index=1)]
    sm=side[st.selectbox('旁瓣抑制',list(side))]
    k=st.select_slider('旁瓣采样步长（像素）',[1,2,3,4],value=1)
    run=st.button('运行处理链',type='primary',width='stretch')
    st.caption('默认只做旁瓣处理。演示自聚焦时，可将相位改为 0.8，选择最小熵并运行。')
    if 'MATLAB' in sm+method or regen:st.caption('首次启动 MATLAB Engine 可能需要几分钟。')

@st.cache_data(show_spinner=False)
def cached(name,alpha,method,sm,k):
    f=final/('rd_'+name.split()[-1]+'.mat') if name in extra_scenes else p.RESULTS/'rd_demo.mat' if name==src[3] else p.BASE/f'data/ROIs/ROI_{name[-1]}_complex.mat'
    x,extra=p.read_scene(f)
    return x,extra,p.process(x,alpha,method,sm,k)

cfg=dict(scene=scene,injected=alpha,focus=method,side=sm,step=k)
if scene in src[4:]:
    cfg['source']=up.name if up else (Path(tif).name if scene==src[6] else Path(raw).name)
    if scene==src[6]:cfg['start']=[row,col]
if run or 'last' not in st.session_state:
    try:
        with st.spinner('正在计算图像和剖面…'):
            if (scene in src[:4] or scene in extra_scenes) and not regen:
                x,extra,result=cached(scene,alpha,method,sm,k)
            else:
                with tempfile.TemporaryDirectory() as folder:
                    dest=Path(folder)/'out.mat'
                    if scene in src[4:6] and not up:raise ValueError('请先选择 MAT 文件。')
                    if scene==src[6]:
                        from slc_window import read_slc
                        x,meta=read_slc(tif,xml,row,col)
                        x=p.check(x);extra=[];cfg['product']=meta
                    elif scene==src[4]:x,extra=p.read_scene(io.BytesIO(up.getvalue()))
                    else:
                        if scene==src[-1]:
                            if not (Path(raw).is_file() and Path(xml).is_file() and raw.lower().endswith('.dat') and xml.lower().endswith('.xml')):
                                raise ValueError('请确认原始文件和 XML 路径。')
                            p.engine('raw',raw,xml,sys.executable,dest)
                        elif scene==src[5]:
                            temp=Path(folder)/'echo.mat';temp.write_bytes(up.getvalue());p.engine('demo',dest,temp)
                        else:p.engine('demo',dest)
                        x,extra=p.read_scene(dest)
                    result=p.process(x,alpha,method,sm,k)
            st.session_state.last=(cfg,x,extra,result)
    except Exception as exc:
        st.error('本次未生成结果。'+str(exc))
        st.stop()

info,ref,extra,(zs,rows,coeff)=st.session_state.last

st.title('复数影像处理')
st.caption(f"{info['scene']}　 ·　{info['focus']}　→　{info['side']}　 ·　512 × 512 复数矩阵　 ·　行方位，列距离")
if any(info.get(key)!=val for key,val in cfg.items()):st.info('下方仍显示上一次运行结果。点击左侧运行按钮应用新参数。')
cols=st.columns(4)
for col,label,value in zip(cols,['注入 α₂','估计 α₂','聚焦后幅度 NRMSE','输出亮像素保留率'],
        [f"{info['injected']:+.2f}",f"{coeff[0]:+.4f}",f"{rows[1]['amplitude_nrmse']:.4g}",f"{rows[2]['bright_pct']:.2f}%"]):
    col.metric(label,value)
tab,prof,bench,rd=st.tabs(['同尺度影像','剖面和相位','单点与弱目标','成像过程'])
with tab:
    for col,z,t in zip(st.columns(3),zs,['输入','自聚焦后','旁瓣处理后']):
        with col:
            st.markdown('**'+t+'**')
            st.image(p.preview(z,abs(ref).max()),width='stretch')
    st.caption('灰度范围 −45～0 dB，共用注入前参考图峰值。亮像素按参考峰值 −20 dB 统计。原图不具有无旁瓣真值。')
    df=pd.DataFrame(rows).rename(columns=dict(method='环节',amplitude_nrmse='幅度 NRMSE',entropy_bits='熵 / bit',contrast='对比度',bright_pct='亮像素 / %',peak_change_db='峰值变化 / dB',phase_rms_deg='相位 RMS / °',seconds='时间 / s'))
    st.dataframe(df,hide_index=True,width='stretch')
    st.download_button('导出复数 MAT、图像、参数及指标',p.export(ref,zs,rows,coeff,info),'SAR_results.zip','application/zip',type='primary')
with prof:
    r,c=np.unravel_index(abs(ref).argmax(),ref.shape)
    st.caption(f'取参考峰值所在行列，行 {r+1}、列 {c+1}。横坐标为零基像素序号，纵坐标为相对幅度 dB。')
    for j,col in enumerate(st.columns(2)):
        with col:
            st.markdown(['**方位向**','**距离向**'][j])
            st.line_chart(pd.DataFrame({t:np.maximum(-75,p.lin.db20(abs(z[:,c] if j==0 else z[r,:])/abs(ref).max())) for t,z in zip(['输入','自聚焦','输出'],zs)}),height=260)
    st.markdown('**方位频域相位 / rad**')
    st.line_chart(pd.DataFrame({'注入':np.fft.fftshift(p.phase_vector(512,[info['injected']])),'估计':np.fft.fftshift(p.phase_vector(512,coeff))}),height=220)
with bench:
    st.caption('固定单点与弱目标仿真记录。独立于左侧场景，不能当作真实影像的真值指标。')
    st.image(str(p.BASE/'results/guo_sar/point_profiles.png'),width='stretch')
    for f in ('point','weak_all'):
        st.dataframe(pd.read_csv(p.BASE/f'results/guo_sar/{f}.csv'),hide_index=True,width='stretch')
with rd:
    if extra:
        for col,arr,t in zip(st.columns(2),extra,['原始回波','距离压缩']):
            col.markdown('**'+t+'**');col.image(p.preview(arr,arr.max()),width='stretch')
        st.caption('回波与压缩图各用本阶段峰值归一化，仅作过程检查。下图为 RD 中心裁剪结果。')
        st.image(p.preview(ref,abs(ref).max()),width=430)
    else:
        st.info('当前从复数 SLC 开始处理。选择 RD 五点仿真可查看原始回波、距离压缩和成像结果。')
        if info['scene'] in src[:3]:
            st.json(p.json.loads((p.BASE/'results/guo_sar/slc.json').read_text(encoding='utf-8')),expanded=False)
        elif 'product' in info: st.json(info['product'])
