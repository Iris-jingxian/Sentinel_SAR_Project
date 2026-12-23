function SL_lin_run_sva(inputMat,outputMat,step,rowAxis,varName)
% For real ROI: explicit integer shift and axis convention, no blind
% PSLR claim for extended targets. Output preserves input scale and shape.
if nargin<5, varName='roi_complex'; end
if nargin<4, rowAxis='azimuth'; end
assert(any(strcmp(rowAxis,{'azimuth','range'})));
s=load(inputMat,varName);
assert(isfield(s,varName),'MAT variable missing');
X=s.(varName);
assert(isnumeric(X)&&ismatrix(X)&&~isreal(X),'Complex matrix required');
X=double(X);
tic; Y=SL_lin_sva2d(X,step,[2 1]); elapsed=toc;
sva_complex=Y; original_complex=X; row_axis=rowAxis; sva_step=step;
folder=fileparts(outputMat); if ~isempty(folder)&&~isfolder(folder), mkdir(folder); end
save(outputMat,'sva_complex','original_complex','row_axis','sva_step','elapsed','-v7');
ref=max(abs(X(:))); assert(ref>0,'All-zero input');
fig=figure('Visible','off','Color','w');
subplot(1,2,1); imagesc(20*log10(max(abs(X)/ref,1e-12)),[-45 0]); axis image; title('Original'); colorbar;
subplot(1,2,2); imagesc(20*log10(max(abs(Y)/ref,1e-12)),[-45 0]); axis image; title('SVA'); colorbar; colormap gray;
[p,n]=fileparts(outputMat); saveas(fig,fullfile(p,[n '.png'])); close(fig);
fprintf('SVA completed in %.3f s. Output %s\n',elapsed,outputMat);
end
