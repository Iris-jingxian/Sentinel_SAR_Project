function guo_compare()
% 在 MATLAB 中独立执行网络，比较两端的复数输出。
base=fileparts(mfilename('fullpath'));
out=fullfile(base,'..','..','results','guo_sar');
names=["point";"roi1";"roi2";"roi3"];
rows=[];
for j=1:numel(names)
    S=load(fullfile(out,names(j)+"_mask.mat"));
    x=S.original_complex;
    if j==1, step=[4 4]; else, step=[1 1]; end
    tic;
    y=guo_predict(x,step);
    elapsed=toc;
    err=max(abs(y(:)-S.network_complex(:)));
    rel=err/max(abs(x(:)));
    nr=norm(y-S.network_complex,'fro')/norm(S.network_complex,'fro');
    assert(rel<1e-5 && nr<1e-5,'Mismatch with Python');
    rows(end+1,:)=[err,rel,nr,elapsed];
end
T=addvars(array2table(rows,'VariableNames',{'max_abs','relative_to_peak','relative_l2','matlab_s'}), ...
    names,'Before',1,'NewVariableNames','sample');
writetable(T,fullfile(out,'matlab_comparison.csv'));disp(T);
end
