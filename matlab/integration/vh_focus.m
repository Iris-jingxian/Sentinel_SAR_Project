function vh_focus(src,xmlFile,out)
% Stripmap S2 VH. Input is the complex, time-aligned strip from vh_prepare.
s=load(src);
[n,m]=size(s.z);
assert(n==2048 && m==8192);
C=299792458; lambda=C/s.fc;
xml=readstruct(xmlFile);
proc=xml.imageAnnotation.processingInformation.swathProcParamsList.swathProcParams;
fm=xml.generalAnnotation.azimuthFmRateList.azimuthFmRate;
times=[fm.azimuthTime].';
if ~isdatetime(times), times=datetime(times,'InputFormat',"yyyy-MM-dd'T'HH:mm:ss.SSSSSS"); end
times.TimeZone='UTC';
[~,j]=min(abs(posixtime(times)-s.utc));
coef=fm(j).azimuthFmRatePolynomial;
if isstruct(coef),coef=coef.Text;end
if ~isnumeric(coef),coef=sscanf(char(coef),'%f');end
f=ifftshift(-m:m-1)*s.Fr/(2*m);
H=single(win(f,proc.rangeProcessing).*exp(1i*pi*f.^2/s.Kr));
q=complex(zeros(n,1024,'single'));
for k=1:64:n
    ii=k:k+63;
    tmp=ifft(fft(s.z(ii,:),2*m,2).*H,[],2);
    q(ii,:)=tmp(:,m/2-511:m/2+512);
end
raw_preview=abs(s.z(1:8:end,1:16:end));
compressed_preview=abs(q(1:8:end,1:2:end));
s=rmfield(s,'z');
tau=s.tau-s.Tp/2+(-512:511)/s.Fr;
R=C/2*tau;
fa=ifftshift(-n/2:n/2-1).'*s.PRF/n;
fa=mod(fa-s.dc+s.PRF/2,s.PRF)-s.PRF/2+s.dc;
wa=win(fa-s.dc,proc.azimuthProcessing);
ka=polyval(flip(double(coef(:))),tau-double(fm(j).t0));
v2=-lambda*R.*ka/2;
D=sqrt(1-(lambda*fa).^2/(4*v2(513)));
invK=C*R(513)*fa.^2./(2*v2(513)*s.fc^3*D.^3);
fr=ifftshift(-512:511)*s.Fr/1024;
u=ifft(fft(fft(q,[],1),[],2).*single(exp(-1i*pi*invK.*fr.^2)),[],2);
col=257:768;
v=complex(zeros(n,512,'single'));
taper=kaiser(12,4).';
for k=1:n
    r=col+(1/D(k)-1)*tau(col)*s.Fr;
    ix=floor(r(:))+(-5:6);
    w=sinc(r(:)-ix).*taper;
    line=u(k,:);
    v(k,:)=sum(line(ix).*single(w./sum(w,2)),2).';
end
Da=sqrt(1-(lambda*fa).^2./(4*v2(col)));
h=single(wa.*exp(1i*4*pi/lambda*R(col).*(Da-1)));
im=ifft(v.*h,[],1);
roi_complex=im(769:1280,:);
assert(all(isfinite(roi_complex),'all'));
save(out,'roi_complex','raw_preview','compressed_preview','-v7');
end
function w=win(f,node)
assert(strcmpi(node.windowType,'Hamming'));
B=double(node.processingBandwidth); a=double(node.windowCoefficient);
w=(abs(f)<=B/2).*(a+(1-a)*cos(2*pi*f/B));
end
