function lin_demo_sva(outDir)
% Independent 512x512 ideal point-response experiment; not L0/RD or SLC.
% Reproduces same single-point scenario as Python, then cross-checks if
% Python fixture available. Weak sweep and network comparison: Python.
here=fileparts(mfilename('fullpath'));
if nargin<1, outDir=fullfile(here,'..','..','results','lin_sidelobe','matlab_sim'); end
if ~isfolder(outDir), mkdir(outDir); end
n=512; k=[4 4]; center=[255.25 256.35]+1;
[r,c]=ndgrid(1:n,1:n);
X=local_sinc((r-center(1))/k(1)).*local_sinc((c-center(2))/k(2))*exp(1i*0.7);
tic; Y=lin_sva2d(X,k); elapsed=toc;
[~,i]=max(abs(X(:))); [rr,cc]=ind2sub(size(X),i); rc=[rr cc];
gate=[ceil(center(1)-k(1)) floor(center(1)+k(1)); ceil(center(2)-k(2)) floor(center(2)+k(2))];
T=lin_point_metrics(X,Y,rc,gate,48,'azimuth',[NaN NaN],'SVA');
writetable(T,fullfile(outDir,'single_point_metrics.csv'));
original_complex=X; sva_complex=Y; row_axis='azimuth'; sva_step=k;
save(fullfile(outDir,'single_point.mat'),'original_complex','sva_complex','elapsed','row_axis','sva_step','-v7');
fig=figure('Visible','off','Color','w'); ref=max(abs(X(:)));
for d=1:2
    subplot(1,2,d); hold on;
    if d==1, a=X(rr-48:rr+48,cc); b=Y(rr-48:rr+48,cc); label='Azimuth';
    else, a=X(rr,cc-48:cc+48); b=Y(rr,cc-48:cc+48); label='Range'; end
    plot(-48:48,20*log10(max(abs(a)/ref,1e-12)));
    plot(-48:48,20*log10(max(abs(b)/ref,1e-12)));
    ylim([-85 3]); grid on; title(label); xlabel('Offset (pixels)'); ylabel('Amplitude (dB)'); legend('Original','SVA');
end
saveas(fig,fullfile(outDir,'profiles.png')); close(fig);
fixture=fullfile(here,'..','..','results','lin_sidelobe','simulation','single_point.mat');
if isfile(fixture)
    P=load(fixture,'original_complex','sva_complex');
    inputErr=max(abs(X(:)-P.original_complex(:)));
    outputErr=max(abs(Y(:)-P.sva_complex(:)));
    fprintf('Python/MATLAB max abs error: input %.3g, output %.3g\n',inputErr,outputErr);
    assert(inputErr<1e-10&&outputErr<1e-10,'Cross-language numerical mismatch.');
end
disp(T);
end
function y=local_sinc(x)
y=ones(size(x)); m=x~=0; y(m)=sin(pi*x(m))./(pi*x(m));
end
