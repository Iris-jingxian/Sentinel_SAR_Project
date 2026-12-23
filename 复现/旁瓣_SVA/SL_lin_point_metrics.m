function T = SL_lin_point_metrics(X,Y,rc,gate,span,rowAxis,spacing,method)
% Fixed reference peak and fixed first-null gate (inclusive), same span
% for all methods. rc and gate are MATLAB 1-based: gate=[rlo rhi; clo chi].
% Use only isolated point targets with justified gates, not arbitrary ROI.
% rowAxis='azimuth' for SLC, 'range' for older RD script.
% spacing=[row col] pixel spacing (optional; NaN if unavailable).
if nargin<6, rowAxis='azimuth'; end
if nargin<7, spacing=[NaN NaN]; end
if nargin<8, method='SVA'; end
assert(isequal(size(X),size(Y)) && ismatrix(X),'Shape mismatch');
assert(all(isfinite(X(:))) && all(isfinite(Y(:))),'Nonfinite input');
assert(any(strcmp(rowAxis,{'azimuth','range'})));
assert(numel(rc)==2 && all(rc==round(rc)));
assert(isequal(size(gate),[2 2]));
assert(isscalar(span) && span==round(span) && span>0);
assert(all(rc-span>=1) && all(rc+span<=size(X)),'Profile window truncated');
if strcmp(rowAxis,'azimuth'), axesName={'azimuth','range'};
else, axesName={'range','azimuth'}; end
P0={X(rc(1)-span:rc(1)+span,rc(2)), X(rc(1),rc(2)-span:rc(2)+span).'};
P1={Y(rc(1)-span:rc(1)+span,rc(2)), Y(rc(1),rc(2)-span:rc(2)+span).'};
methods={'Original',method}; axisCol={}; methCol={}; values=[];
for d=1:2
    g=gate(d,:)-(rc(d)-span)+1;
    assert(g(1)>1 && g(2)<2*span+1 && g(1)<=span+1 && g(2)>=span+1,'Invalid main gate');
    ref=measure(P0{d},g);
    for m=1:2
        if m==1, p=P0{d}; else, p=P1{d}; end
        a=measure(p,g);
        peakLoss = db20(abs(Y(rc(1),rc(2)))/max(abs(X(rc(1),rc(2))),realmin));
        phaseErr = NaN;
        if abs(Y(rc(1),rc(2)))>0 && abs(X(rc(1),rc(2)))>0
            phaseErr=angle(Y(rc(1),rc(2))*conj(X(rc(1),rc(2))))*180/pi;
        end
        if m==1, peakLoss=0; phaseErr=0; end
        change=100*(a(3)/ref(3)-1);
        axisCol{end+1,1}=axesName{d}; %#ok<AGROW>
        methCol{end+1,1}=methods{m}; %#ok<AGROW>
        values(end+1,:)=[a(1:3),a(3)*spacing(d),change,peakLoss,phaseErr,a(4)-(span+1)]; %#ok<AGROW>
    end
end
T=table(methCol,axisCol,values(:,1),values(:,2),values(:,3),values(:,4),values(:,5),values(:,6),values(:,7),values(:,8), ...
    'VariableNames',{'method','axis','pslr_db','islr_db','width_3db_px','width_3db_m','width_change_pct','reference_pixel_amp_change_db','reference_pixel_phase_error_deg','profile_peak_offset_px'});
end
function a=measure(z,g)
p=abs(double(z(:))); idx=g(1):g(2);
[peak,j]=max(p(idx)); j=idx(j);
side=true(size(p)); side(idx)=false;
if peak<=0, a=[NaN NaN NaN NaN]; return; end
pslr=db20(max(p(side))/peak);
islr=10*log10(max(sum(p(side).^2)/sum(p(idx).^2),1e-24));
t=peak/sqrt(2);
l=find(p(1:j)<t,1,'last');
r=find(p(j:end)<t,1,'first');
width=NaN;
if ~isempty(l) && ~isempty(r)
    r=r+j-1;
    xl=l+(t-p(l))/(p(l+1)-p(l));
    xr=r-1+(t-p(r-1))/(p(r)-p(r-1));
    if xl>=g(1)-1 && xr<=g(2)+1, width=xr-xl; end
end
a=[pslr islr width j];
end
function d=db20(x)
d=20*log10(max(x,1e-12));
end
