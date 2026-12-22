function group_rd(out,source)
% Fixed-parameter classroom RD. Output row = azimuth. Original RD kernel attributed to the B group.
C=299792458;fc=5.405e9;lambda=C/fc;Fr=8.341e7;PRF=1612.8;Vr=7100;R0=8.5e5;Tp=50e-6;Br=40e6;Kr=Br/Tp;
Na=1024;Nr=2048;
if nargin>1 && ~isempty(source)
    S=load(source,'echo'); echo=S.echo;
    assert(isequal(size(echo),[Nr Na]) && ~isreal(echo) && all(isfinite(echo(:))),'Expected complex 2048 x 1024 echo, range x azimuth');
else
    ta=(-Na/2:Na/2-1)/PRF;tr=(-Nr/2:Nr/2-1)'/Fr+2*R0/C;
    echo=complex(zeros(Nr,Na));
    pts=[0 0 1;-480 -220 .8;435 -230 .9;-505 260 .7;510 250 .6];
    for k=1:5
        R=sqrt((R0+pts(k,2))^2+(Vr*ta-pts(k,1)).^2);
        tau=tr-2*R/C;
        echo=echo+pts(k,3)*(abs(tau)<=Tp/2).*exp(1i*pi*Kr*tau.^2-1i*4*pi*R/lambda);
    end
end
[z,pc]=run_rd_algorithm(echo,Na,Nr,Fr,PRF,Vr,R0,Tp,Br,Kr,0,lambda);
roi_complex=z(769:1280,257:768).';
raw_preview=single(abs(echo(1:4:end,1:2:end).'));
compressed_preview=single(abs(pc(1:4:end,1:2:end).'));
assert(any(abs(roi_complex(:))>0) && all(isfinite(roi_complex(:))));
save(out,'raw_preview','compressed_preview','roi_complex','-v7');
end
function [DATA,compressed] = run_rd_algorithm(echo, Na, Nr, Fr, PRF, Vr, R0, Tp, Br, Kr, Fdc, lambda)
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

    compressed=DATA;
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
