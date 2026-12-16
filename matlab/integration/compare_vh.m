function compare_vh(workdir,xml,folder)
rows=[];
for pulse=[19139,10000,28000]
    file=fullfile(folder,sprintf('matlab_%d.mat',pulse));
    vh_focus(fullfile(workdir,num2str(pulse),'echo.mat'),xml,file);
    a=load(file);
    b=load(fullfile(folder,sprintf('rd_%d.mat',pulse)));
    x=double(a.roi_complex);
    y=double(b.roi_complex);
    rows(end+1,:)=[pulse,max(abs(x-y),[],'all')/max(abs(y),[],'all'),norm(x-y,'fro')/norm(y,'fro'),corr2(abs(x),abs(y))];
end
T=array2table(rows,'VariableNames',{'start','max_relative','relative_l2','amplitude_corr'});
writetable(T,fullfile(folder,'cross_vh.csv'));disp(T);
assert(all(rows(:,3)<1e-4));
end
