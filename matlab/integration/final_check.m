function final_check
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(fullfile(root,'matlab','guo_sar'),fullfile(root,'matlab','lin_sidelobe'));
set(groot,'defaultFigureVisible','off');
out=fullfile(root,'results','final');
guo_compare();
lin_demo_sva(fullfile(out,'single'));
for k=1:3
    inp=fullfile(root,'data','ROIs',sprintf('ROI_%d_complex.mat',k));
    dest=fullfile(root,'results','lin_sidelobe',sprintf('roi%d_local',k),'sva.mat');
    lin_run_sva(inp,dest,[1 1],'azimuth','roi_complex');
end
lin_real_roi_checks(fullfile(out,'lin'));
if exist('gpuDeviceCount','file') && license('test','Distrib_Computing_Toolbox') && gpuDeviceCount>0
    group_gpu();
else
    disp('GPU recheck skipped. Archived gpu.csv is unchanged.');
end
disp('FINAL_MATLAB_OK');
end
