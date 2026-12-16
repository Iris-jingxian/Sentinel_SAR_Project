function vh_rd(inputFile,xmlFile,pythonExe,out)
% Adapted from B group Read_Data_RD.m. The defaults target the specific S2 VH acquisition.
assert(isfile(inputFile) && isfile(xmlFile) && isfile(pythonExe),'Missing RAW, SLC annotation or Python');
Na=2048; startPulse=19139; Nfast=8192; fc=5.405e9; C=299792458;
[echo, info] = group_read_raw(inputFile, Na, ...
    'StartPulse', startPulse, ...
    'CarrierFrequencyHz', fc, ...
    'Python', pythonExe, 'OutputFile', fullfile(fileparts(out),'decoded.mat'), ...
    'Polarization', 'VH', ...
    'Plot', false);

[echo, info]                    = IQ_correction(echo, info);   % 先对原始有效样本进行 IQ 校正
[echo, info]                    = echo_SWST(echo, info);       % 再对齐各脉冲的接收窗口
[echo, info]                    = group_delay(echo, info, inputFile,xmlFile); % 漂移与内部时延补偿
info                            = doppler_geo_parameter(info); % XML 多普勒、轨道与几何参数

Nr                              = size(echo,2);
r_start                         = floor(Nr/2)-Nfast/2+1;
r_end                           = floor(Nr/2)+Nfast/2;

fc                              = info.radar.fc;
lambda                          = info.radar.lambda;
Fr                              = info.radar.range_sample_rate_hz;
PRF                             = info.radar.prf_hz;

tmp                             = info.packet_metadata.values;
idx                             = tmp.Signal_Type == 0 & tmp.selected_row_zero_based >= 0;
Tp                              = unique(tmp.Tx_Pulse_Length(idx));
Kr                              = unique(tmp.Tx_Ramp_Rate(idx));
Br                              = unique(abs(tmp.Tx_Ramp_Rate(idx)).*tmp.Tx_Pulse_Length(idx));
tr                              = info.radar.swst_reference_s+info.radar.decimation_transient_delay_s+(0:Nr-1)/Fr;
rSlant                          = info.radar.slant_range_m;
ta                              = info.radar.pulse_time_relative_s;
ta                              = ta-ta(end/2-1);
S_ECEF                          = info.orbit.pulse_position_ecef_m;
vS_ECEF                         = info.orbit.pulse_velocity_ecef_mps;
qS                              = info.attitude.quaternion;
fa                              = (-Na/2:Na/2-1)*PRF/Na;
Np                              = ceil(Tp*Fr);

fc_start                        = tmp.Tx_Pulse_Start_Frequency(idx);


%% 距离选择
raw_preview=single(abs(echo(1:16:end,round(linspace(1,Nr,512)))));
DATA = echo(:,r_start:r_end).';
tr                              = tr(r_start:r_end).';
rSlant                          = rSlant(r_start:r_end).';
Nr                              = size(DATA,1);
clear echo;

%% ------------------ Main_RADARSAT_1_Strimap_RDA.m -----------------------
% 参数
Vr                              = info.geometry.center_equivalent_velocity_mps;
dR                              = info.radar.range_sample_spacing_m;
Tr0                             = info.radar.slant_range_time_s(1);
R0                              = info.radar.slant_range_m(1);
tnrn                            = (-Nr/2:Nr/2-1)/Fr;
fr                              = (-Nr/2:Nr/2-1)/Nr*Fr;
Ka                              = info.doppler.center_azimuth_fm_rate_hz_s;
Fdc                             = info.doppler.center_centroid_hz;
SquintAngle                     = asin(lambda*Fdc/2/Vr);
AzimuthBeamWidth                = lambda*PRF/2/Vr/cos(SquintAngle);
Rs                              = info.radar.center_slant_range_m;
dA                              = Vr/PRF;
xCenter                         = Rs*Fdc*lambda/2/Vr;
yCenter                         = sqrt(Rs^2-xCenter^2);
La                              = Rs*AzimuthBeamWidth/cos(SquintAngle);
TLa                             = La/Vr;
Ba                              = abs(TLa*Ka);
NLa                             = floor(La/dA);
ta                              = ta.';

% 距离多普勒成像算法处理 精确RCMC+方式2(精确方式)SRC
% -------------------------------------------------------------------------
% DATA      : 转置后的原始数据(列为距离,行为方位)
% SARPara   : SAR系统参数
% ImagePara : 成像参数
%
% DATA      : 成像数据
% -------------------------------------------------------------------------
% 2022-12-02  Junxu Wang  创建
% 2022-12-02  Junxu Wang  完成调试
%                         为了补零不混叠,作FFT的次数比理论的上多
% 2022-12-04  Junxu Wang  方位匹配滤波器与距离相关
% 2022-12-07  Junxu Wang  SRC滤波器改为固定距离
% 2022-12-24  Junxu Wang  修正二次距离压缩方式
% -------------------------------------------------------------------------
% TODO:考虑校正斜视角引起的方位偏移. (待确认)

Rref                            = Rs*cos(SquintAngle);
NfftR                           = 2^nextpow2(Np + Nr - 1);
fa                              = fa + Fdc;

% 脉冲压缩
NHf                             = (-NfftR / 2 : NfftR / 2 - 1)' / NfftR * Fr;
Nzero                           = fix((Fr - Br) / Fr * NfftR / 2) * 2;
% WinR                            = padarray(kaiser(NfftR - Nzero, 2.5), [Nzero/2 0], 0);
WinR                            = padarray(ones(NfftR - Nzero, 1), [Nzero/2 0], 0);
Hf                              = WinR .* exp(1j * pi * NHf.^2 ./ Kr);

% % 为了处理大数据,采用循环而不用矩阵运算减低对内存的要求
% for aa = 1:Na
%     if mod(aa, 128) == 0
%         fprintf('RC Processing: %d / %d\n', aa, Na);
%     end
%
%     temp   = DATA(:,aa) * exp(-1j*2*pi*Fdc*ta(aa));     % 方位多普勒校正
%     temp   = padarray(temp, [(NfftR - Nr)/2 0], 0);     % 回波数据两边补零
%     temp   = fftshift(ifft(...                          % 脉冲压缩
%                          fft(ifftshift(temp, 1)) .* ifftshift(Hf, 1)), 1);
%     DATA(:,aa) = temp(NfftR / 2 - Nr / 2 + 1: ...          % 舍去补零区
%                       NfftR / 2 + Nr / 2);
% end

for first=1:64:Na
    ii=first:min(first+63,Na);
    temp=DATA(:,ii).*exp(-1j*2*pi*Fdc*ta(ii));
    temp=padarray(temp,[(NfftR-Nr)/2 0],0);
    temp=fftshift(ifft(fft(ifftshift(temp,1),[],1).*ifftshift(Hf,1),[],1),1);
    DATA(:,ii)=temp((NfftR-Nr)/2+(1:Nr),:);
end
clear temp Hf;
compressed_preview=single(abs(DATA(1:32:end,1:16:end).'));



% 二次距离压缩
% -------------------------------------------------------------------------
DATA                            = fftshift(fft2(ifftshift(DATA)));
D                               = sqrt(1-(lambda*fa/2/Vr).^2); % 徙动因子[式(6.24)]
Ksrc                            = 2*Vr^2*fc^3*D.^3./(C*Rref*fa.^2); % SRC滤波器调频率[式(6.22)]
fr                              = fr.';

for first=1:64:Na
    ii=first:min(first+63,Na);
    DATA(:,ii)=DATA(:,ii).*exp(-1j*pi*fr.^2./Ksrc(ii));
end
DATA=fftshift(ifft(ifftshift(DATA,1),[],1),1);
Rrefs=Rs+tnrn*C/2;
% Eight-tap normalized sinc with the same circular boundary as group_raw.
for aa=1:Na
    shift=(Rrefs.'/D(aa)-Rrefs.')/dR;
    u=ceil(shift);
    taps=-4:3;
    weights=sinc((u-shift)+taps);
    weights=weights./sum(weights,2);
    idx=mod((0:Nr-1).'+u+taps,Nr)+1;
    col=DATA(:,aa);
    DATA(:,aa)=sum(weights.*col(idx),2);
end

% 方位压缩
% -------------------------------------------------------------------------
NfftA                           = 2^nextpow2(NLa + Na - 1); % 方位向FFT点数
Fnan                            = Fdc*1 + (-NfftA/2:NfftA/2-1)/NfftA * PRF;
fbase                           = (-NfftA/2:NfftA/2-1)/NfftA * PRF;

D                               = sqrt(1-(lambda*Fnan/2/Vr).^2); % 徙动因子[式(6.24)]
Dc                              = sqrt(1-(lambda*Fdc/(2*Vr))^2);
% WinA                            = kaiser(NfftA, 2.5); % 生成Kaiser窗
WinA                            = ones(NfftA, 1);

eta_c=-lambda*Rrefs.'*Fdc/(2*Vr^2*Dc);
for first=1:64:Nr
    ii=first:min(first+63,Nr);
    Ha=exp(1j*4*pi*Rrefs(ii).'*D*fc/C).*exp(-1j*2*pi*eta_c(ii)*fbase);
    temp=fftshift(ifft(ifftshift(DATA(ii,:),2),[],2),2);
    temp=padarray(temp,[0 (NfftA-Na)/2],0);
    temp=fftshift(ifft(fft(ifftshift(temp,2),[],2).*ifftshift(Ha,2),[],2),2);
    DATA(ii,:)=temp(:,(NfftA-Na)/2+(1:Na));
end
center_utc=info.shift_delay_correction.pulse_time_posix_s(Na/2+1);
center_tau=info.radar.slant_range_time_s(r_start+Nfast/2);
roi_complex=DATA(end/2-255:end/2+256,end/2-255:end/2+256).';
save(out,'roi_complex','raw_preview','compressed_preview','center_utc','center_tau','Fdc','Vr','PRF','Fr','Tp','Na','Nfast','startPulse','-v7');
end
