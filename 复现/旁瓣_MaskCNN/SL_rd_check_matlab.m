function SL_rd_check_matlab()
% B-07 复核。沿用朱静娴组内 MultiTarget_Simulation_and_Profile.m 的参数与 RD 函数。
base = fileparts(mfilename('fullpath'));
out = fullfile(base,'结果');
if ~exist(out,'dir'), mkdir(out); end
C=299792458; fc=5.405e9; lambda=C/fc; Fr=8.341e7; PRF=1612.8;
Vr=7100; R0=8.5e5; Tp=50e-6; Br=40e6; Kr=Br/Tp; Na=1024; Nr=2048;
dR=C/(2*Fr); dA=Vr/PRF;
ta=(-Na/2:Na/2-1)/PRF; tr=(-Nr/2:Nr/2-1)'/Fr+2*R0/C;
% 行为距离，列为方位。每行输入为方位偏移、距离偏移（米）、幅度。
targets=[0 0 1; -1100 -500 .8; 1080 -520 .9; -1050 510 .7; 1120 500 .6];
records=[];
for scene=1:2
    if scene==1, pts=[.5*dA .5*dR 1]; else, pts=targets; end
    echo=complex(zeros(Nr,Na));
    for k=1:size(pts,1)
        R=sqrt((R0+pts(k,2))^2+(Vr*ta-pts(k,1)).^2);
        tau=tr-2*R/C;
        echo=echo+pts(k,3)*(abs(tau)<=Tp/2).*exp(1i*pi*Kr*tau.^2-1i*4*pi*R/lambda);
    end
    z=run_rd_algorithm(echo,Na,Nr,Fr,PRF,Vr,R0,Tp,Br,Kr,0,lambda);
    img=abs(z); img=img/max(img(:));
    assert(all(isfinite(img(:))));
    for k=1:size(pts,1)
        rr=Nr/2+1+pts(k,2)/dR; cc=Na/2+1+pts(k,1)/dA;
        rows=round(rr)+(-16:16); cols=round(cc)+(-16:16);
        local=img(rows,cols);
        [peak,idx]=max(local(:)); [ir,ic]=ind2sub(size(local),idx);
        r=rows(ir); c=cols(ic);
        wr=width3(img(:,c),r); wa=width3(img(r,:),c);
        records(end+1,:)=[scene k pts(k,:) rr cc r c hypot(rr-r,cc-c) peak wr wa wr*dR wa*dA];
        if scene==1
            offset=(-40:40)';
            profile=table(offset,img(r+offset,c),img(r,c+offset)', ...
                'VariableNames',{'offset','range','azimuth'});
            writetable(profile,fullfile(out,'rd_profile.csv'));
        end
    end
    if scene==2
        % 以 2 x 2 最大值降采样，仅供全景展示。测量均取自原分辨率。
        overview=max(max(img(1:2:end,1:2:end),img(2:2:end,1:2:end)), ...
                     max(img(1:2:end,2:2:end),img(2:2:end,2:2:end)));
        save(fullfile(out,'rd_overview.mat'),'overview','dA','dR','targets','-v7');
    end
end
T=array2table(records,'VariableNames',{'scene','id','az_m','range_m','amplitude','expected_row','expected_col','row','col','error_px','relative_peak','range_width_px','az_width_px','range_width_m','az_width_m'});
writetable(T,fullfile(out,'rd_points.csv')); disp(T);
end

function w=width3(p,j)
t=p(j)/sqrt(2);
l=find(p(1:j)<t,1,'last'); r=j-1+find(p(j:end)<t,1,'first');
assert(~isempty(l)&&~isempty(r));
w=(r-1)+(t-p(r-1))/(p(r)-p(r-1)) - (l+(t-p(l))/(p(l+1)-p(l)));
end

% 以下 RD 函数取自组内 MultiTarget_Simulation_and_Profile.m，保留算法参数和运算顺序。
function DATA = run_rd_algorithm(echo, Na, Nr, Fr, PRF, Vr, R0, Tp, Br, Kr, Fdc, lambda)
    % 这段直接复用了你上周 simulate_point.m 中的核心算法
    DATA = echo;
    Np = ceil(Tp * Fr);
    tnrn = (-Nr/2 : Nr/2-1) / Fr;
    fr = (-Nr/2 : Nr/2-1) / Nr * Fr;
    fa = (-Na/2 : Na/2-1) / Na * PRF;
    SquintAngle = asin(lambda * Fdc / 2 / Vr);
    Rs = R0;
    dR = 299792458 / (2 * Fr);
    Rref = Rs * cos(SquintAngle);

    % 3.1 距离压缩
    NfftR = 2^nextpow2(Np + Nr - 1);
    NHf = (-NfftR/2 : NfftR/2-1).' / NfftR * Fr;
    Nzero = fix((Fr - Br) / Fr * NfftR / 2) * 2;
    WinR = padarray(ones(NfftR - Nzero, 1), [Nzero/2 0], 0);
    Hf = WinR .* exp(1j * pi * NHf.^2 ./ Kr);
    temp = DATA .* exp(-1j * 2 * pi * Fdc * ta_gen(Na, PRF));
    temp = padarray(temp, [(NfftR - Nr)/2 0], 0);
    temp = fftshift(ifft(fft(ifftshift(temp, 1)) .* ifftshift(Hf, 1)), 1);
    DATA = temp(NfftR/2 - Nr/2 + 1 : NfftR/2 + Nr/2, :);

    % 3.2 SRC
    fa = fa + Fdc;
    DATA = fftshift(fft2(ifftshift(DATA)));
    D = sqrt(1 - (lambda * fa / 2 / Vr).^2);
    Ksrc = 2 * Vr^2 * 5.405e9^3 * D.^3 ./ (299792458 * Rref * fa.^2);
    Ksrc(fa == 0) = inf;
    fr = fr.';
    Hsrc = exp(-1j * pi * fr.^2 ./ Ksrc);
    DATA = DATA .* Hsrc;
    DATA = fftshift(ifft(ifftshift(DATA, 1), [], 1), 1);

    % 3.3 RCMC
    Rgrid = Rs + tnrn * 299792458 / 2;
    RCM = Rgrid.' ./ D - Rgrid.';
    N_RCM = ceil(RCM / dR);
    F_RCM = N_RCM - RCM / dR;
    NKel = 8;
    DATA_RCMC = zeros(Nr, Na);
    for aa = 1 : Na
        for rr = 1 : Nr
            SincKel = sinc(F_RCM(rr,aa) - NKel/2 : 1 : F_RCM(rr,aa) + NKel/2 - 1);
            SincKel = SincKel / sum(SincKel);
            kk = rr + N_RCM(rr, aa);
            kk = rem(kk, Nr);
            if kk == 0, kk = Nr; end
            if (kk - NKel/2) < 1 || (kk + NKel/2 - 1) > Nr
                nn = mod((kk - NKel/2 : kk + NKel/2 - 1) - 1, Nr) + 1;
            else
                nn = (kk - NKel/2) : 1 : (kk + NKel/2 - 1);
            end
            DATA_RCMC(rr, aa) = SincKel * DATA(nn, aa);
        end
    end
    DATA = DATA_RCMC;

    % 3.4 方位压缩
    NfftA = 2^nextpow2(2 * Na);
    Fnan = Fdc + (-NfftA/2 : NfftA/2-1) / NfftA * PRF;
    fbase = (-NfftA/2 : NfftA/2-1) / NfftA * PRF;
    D = sqrt(1 - (lambda * Fnan / 2 / Vr).^2);
    Dc = sqrt(1 - (lambda * Fdc / (2 * Vr))^2);
    Ha = exp(1j * 4 * pi * Rgrid.' * D * 5.405e9 / 299792458);
    eta_c = -lambda * Rgrid.' * Fdc / (2 * Vr^2 * Dc);
    Ha = Ha .* exp(-1j * 2 * pi * eta_c * fbase);
    temp = fftshift(ifft(ifftshift(DATA, 2), [], 2), 2);
    temp = padarray(temp, [0 (NfftA - Na)/2], 0);
    for rr = 1 : Nr
        temp(rr, :) = fftshift(ifft(fft(ifftshift(temp(rr, :))) .* ifftshift(Ha(rr, :))));
    end
    DATA = temp(:, NfftA/2 - Na/2 + 1 : NfftA/2 + Na/2);
end

function ta = ta_gen(Na, PRF)
    ta = (-Na/2 : Na/2-1) / PRF;
end
