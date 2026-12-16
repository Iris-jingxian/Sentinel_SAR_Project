function group_gpu()
base=fileparts(mfilename('fullpath'));
out=fullfile(base,'..','..','results','integration');
addpath(fullfile(base,'..','guo_sar'));
assert(gpuDeviceCount>0,'No MATLAB-compatible GPU');
dev=gpuDevice;
disp(dev.Name);
rows=[];
for i=1:3
    S=load(fullfile(base,'..','..','data','ROIs',sprintf('ROI_%d_complex.mat',i)));
    x=double(S.roi_complex);
    tic; cpu=guo_predict(x,[1 1]); t1=toc;
    tic; y=group_predict_gpu(x,[1 1]); t2=toc;
    err=max(abs(y(:)-cpu(:)))/max(abs(x(:)));
    assert(err<1e-5);
    rows(end+1,:)=[i t1 t2 err];
end
T=array2table(rows,'VariableNames',{'roi','cpu_s','gpu_s_including_transfer','max_error_over_input_peak'});
writetable(T,fullfile(out,'gpu.csv'));disp(T);
end
function Y=group_predict_gpu(X, step, weights)
% 复数 SLC 输入，行方位、列距离。step 的次序为 [方位 距离]。
if nargin<2, step=[1 1]; end
if nargin<3
    weights=fullfile(fileparts(mfilename('fullpath')),'..','..','weights','guo_mask.mat');
end
validateattributes(X,{'double','single'},{'2d','nonempty','finite'});
validateattributes(step,{'numeric'},{'vector','numel',2,'positive','integer'});
assert(all(size(X)>8*step(:)'),'Not enough samples for the selected spacing');
X=gpuArray(double(X));
p=structfun(@gpuArray,load(weights),'UniformOutput',false);
gx=axis_gain(X,step(2),p);
gy=axis_gain(X.',step(1),p).';
Y=gather(X.*min(gx,gy));
end

function G=axis_gain(X,k,p)
G=gpuArray.ones(size(X));
jj=1+4*k:size(X,2)-4*k;
for i=1:32:size(X,1)
    ii=i:min(i+31,size(X,1));
    z=X(ii,jj);
    phase=gpuArray.ones(size(z));
    mask=abs(z)>0;
    phase(mask)=conj(z(mask))./abs(z(mask));
    w=gpuArray.zeros(9,numel(z));
    for t=-4:4
        w(t+5,:)=reshape(X(ii,jj+k*t),1,[]);
    end
    s=max(abs(w),[],1); s(s==0)=1;
    u=w(4,:)+w(6,:); v=w(3,:)+w(7,:); c=w(5,:);
    verts=[c;c+.5*u;c+u+.5*v;c+u+v;c+v];
    r=abs(near_zero(real(verts))+1i*near_zero(imag(verts)));
    d=abs(c); d(d==0)=1;
    w=w.*(phase(:).'./s);
    features=[real(w);imag(w);abs(w);r./d];
    h=p.W1*features+p.b1; h=h./(1+exp(-h));
    h=p.W2*h+p.b2; h=h./(1+exp(-h));
    g=1./(1+exp(-(p.W3*h+p.b3)));
    G(ii,jj)=reshape(g,size(z));
end
end

function y=near_zero(a)
y=max(min(a,[],1),0)+min(max(a,[],1),0);
end
