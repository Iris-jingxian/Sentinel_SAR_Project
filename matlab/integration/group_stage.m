function group_stage(infile,outfile,kind,k)
s=load(infile,'x'); x=double(s.x); alpha=[];
switch kind
    case 'sva'
        y=lin_sva2d(x,[k k]);
    case 'entropy'
        [y,alpha]=group_entropy(x);
    case 'cnn'
        y=guo_predict(x,[k k]);
    otherwise
        error('Unknown stage')
end
save(outfile,'y','alpha','-v7');
end
