function T=SL_lin_compare_mat(svaMat,networkMat,rc,gate,span,rowAxis,spacing,outCsv)
% Compare exact same input/output MATs using MATLAB's point metric code.
% rc and gate: 1-based; gate=[rlo rhi;clo chi]. Isolated point only.
% svaMat from lin_run_sva; networkMat from cpu_sidelobe_infer.py.
if nargin<8, outCsv='sidelobe_comparison.csv'; end
if nargin<7, spacing=[NaN NaN]; end
if nargin<6, rowAxis='azimuth'; end
S=load(svaMat,'original_complex','sva_complex');
N=load(networkMat,'original_complex','network_complex');
X=double(S.original_complex); Y=double(S.sva_complex); Z=double(N.network_complex);
assert(isequal(size(X),size(N.original_complex),size(Y),size(Z)),'Shape mismatch');
assert(max(abs(X(:)-double(N.original_complex(:)))) <= 1e-9*max(1,max(abs(X(:)))),'Different input images!');
T=SL_lin_point_metrics(X,Y,rc,gate,span,rowAxis,spacing,'SVA');
U=SL_lin_point_metrics(X,Z,rc,gate,span,rowAxis,spacing,'Network');
T=[T; U(strcmp(U.method,'Network'),:)];
folder=fileparts(outCsv); if ~isempty(folder)&&~isfolder(folder), mkdir(folder); end
writetable(T,outCsv);
disp(T);
end
