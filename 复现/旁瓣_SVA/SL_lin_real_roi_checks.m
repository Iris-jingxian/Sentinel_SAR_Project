function [T,C] = SL_lin_real_roi_checks(outDir)
% Reproduce the three real-ROI diagnostic measurements and ROI 2 profiles.
% Save this file in matlab/lin_sidelobe/ of the project.
% Uses previously generated results/lin_sidelobe/roi*_local/sva.mat.
% These are scene diagnostics, NOT point-target PSLR/ISLR measurements.
% Run: addpath(fullfile(pwd,'matlab','lin_sidelobe')); lin_real_roi_checks
here = fileparts(mfilename('fullpath'));
resultRoot = fullfile(here,'结果');
if nargin < 1
    outDir = fullfile(resultRoot,'real_roi_checks_rerun');
end
if ~isfolder(outDir), mkdir(outDir); end

ROI = (1:3)';
Energy_Change_dB = nan(3,1);
Peak_Change_dB = nan(3,1);
Amplitude_NRMSE = nan(3,1);
Phase_RMS_deg = nan(3,1);
Bright_Retention_pct = nan(3,1);
Bright_Pixel_Count = zeros(3,1);
Phase_Valid_Count = zeros(3,1);
SVA_Step_Row = nan(3,1);
SVA_Step_Col = nan(3,1);

for i = 1:3
    path = fullfile(resultRoot,sprintf('roi%d_local',i),'sva.mat');
    S = load(path);
    X = double(S.original_complex);
    Y = double(S.sva_complex);
    assert(isequal(size(X),size(Y),[512 512]),'Expected matching 512x512 arrays');
    assert(all(isfinite(X(:))) && all(isfinite(Y(:))),'Nonfinite input');
    A = abs(X); B = abs(Y);
    [ref,idx] = max(A(:));
    assert(ref > 0,'Original is all zero');
    Energy_Change_dB(i) = 10*log10(max(sum(B(:).^2)/sum(A(:).^2),1e-24));
    Peak_Change_dB(i) = 20*log10(max(B(idx)/ref,1e-12));
    Amplitude_NRMSE(i) = norm(B(:)-A(:))/norm(A(:));
    bright = A >= ref*10^(-20/20);
    Bright_Pixel_Count(i) = nnz(bright);
    Bright_Retention_pct(i) = 100*nnz(bright & B >= ref*10^(-20/20))/nnz(bright);
    mask = bright & B > 0;
    Phase_Valid_Count(i) = nnz(mask);
    if any(mask(:))
        phaseDiff = angle(Y(mask).*conj(X(mask)))*180/pi;
        Phase_RMS_deg(i) = sqrt(mean(phaseDiff.^2));
    end
    if isfield(S,'sva_step') && numel(S.sva_step)==2
        SVA_Step_Row(i) = S.sva_step(1);
        SVA_Step_Col(i) = S.sva_step(2);
    end
end

T = table(ROI,Energy_Change_dB,Peak_Change_dB,Amplitude_NRMSE, ...
    Phase_RMS_deg,Bright_Retention_pct);
Phase_Valid_pct = 100*Phase_Valid_Count./Bright_Pixel_Count;
coverage = table(ROI,Bright_Pixel_Count,Phase_Valid_Count,Phase_Valid_pct, ...
    SVA_Step_Row,SVA_Step_Col);
disp(T);
disp(coverage);
writetable(T,fullfile(outDir,'real_roi_metrics.csv'));
writetable(coverage,fullfile(outDir,'real_roi_phase_coverage.csv'));

S = load(fullfile(resultRoot,'roi2_local','sva.mat'));
X = double(S.original_complex);
Y = double(S.sva_complex);
if isfield(S,'row_axis')
    assert(strcmp(char(S.row_axis),'azimuth'), ...
        'ROI profile labels assume rows=azimuth, columns=range.');
else
    warning('Axis metadata missing. Assuming SLC rows=azimuth, columns=range.');
end
L = 40;
A = abs(X(L+1:end-L,L+1:end-L));
[~,idx] = max(A(:));
[r,c] = ind2sub(size(A),idx);
r = r+L; c = c+L;
ref = abs(X(r,c));
assert(ref>0,'Zero reference');
dB = @(z) 20*log10(max(abs(z)/ref,1e-12));
C = table(2,r,c,L,ref, ...
    'VariableNames',{'ROI','Row_1based','Col_1based','HalfSpan_px','Original_Amplitude'});
disp(C);
writetable(C,fullfile(outDir,'roi2_candidate.csv'));

fig = figure('Color','w','Position',[100 100 1100 800]);
subplot(2,2,1);
imagesc(-L:L,-L:L,dB(X(r-L:r+L,c-L:c+L)),[-45 0]);
axis image; colorbar; title('Original - Local Region');
subplot(2,2,2);
imagesc(-L:L,-L:L,dB(Y(r-L:r+L,c-L:c+L)),[-45 0]);
axis image; colorbar; title('SVA - Local Region');
colormap gray;
subplot(2,2,3);
plot(-L:L,dB(X(r,c-L:c+L)),'b','LineWidth',1.5);
hold on;
plot(-L:L,dB(Y(r,c-L:c+L)),'r','LineWidth',1.5);
grid on; ylim([-60 5]); legend('Original','SVA');
title('Range Profile'); xlabel('Offset (pixels)'); ylabel('Amplitude (dB)');
subplot(2,2,4);
plot(-L:L,dB(X(r-L:r+L,c)),'b','LineWidth',1.5);
hold on;
plot(-L:L,dB(Y(r-L:r+L,c)),'r','LineWidth',1.5);
grid on; ylim([-60 5]); legend('Original','SVA');
title('Azimuth Profile'); xlabel('Offset (pixels)'); ylabel('Amplitude (dB)');
saveas(fig,fullfile(outDir,'roi2_strong_target_profiles.png'));
fprintf('Saved scene diagnostics to %s\n',outDir);
end
