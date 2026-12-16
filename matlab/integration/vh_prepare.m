function vh_prepare(dat, xml, py, folder, startPulse)
% Prepare a centred strip of corrected echoes. Pulse and range indices are one-based.
if ~isfolder(folder), mkdir(folder); end
n=2048;
[echo,info]=group_read_raw(dat,n,'StartPulse',startPulse,'CarrierFrequencyHz',5.40500045433435e9,...
    'Python',py,'OutputFile',fullfile(folder,'decoded.mat'),'Polarization','VH','Plot',false);
[echo,info]=IQ_correction(echo,info);
[echo,info]=echo_SWST(echo,info);
[echo,info]=group_delay(echo,info,dat,xml);
info=doppler_geo_parameter(info);
assert(all(info.timeline.echo_mask),'This test requires consecutive echo rows.');
mid=floor(size(echo,2)/2)+1;
samples=mid+(-4096:4095);
z=echo(:,samples); clear echo
rad=info.radar;
utc=info.shift_delay_correction.pulse_time_posix_s(n/2+1);
tau=rad.slant_range_time_s(mid);
Fr=rad.range_sample_rate_hz; PRF=rad.prf_hz; fc=rad.fc;
vel=info.geometry.center_equivalent_velocity_mps;
dc=info.doppler.center_centroid_hz;
pkt=info.packet_metadata.values;
idx=pkt.Signal_Type==0 & pkt.selected_row_zero_based>=0;
Tp=unique(pkt.Tx_Pulse_Length(idx)); Kr=unique(pkt.Tx_Ramp_Rate(idx));
assert(isscalar(Tp)&&isscalar(Kr));
save(fullfile(folder,'echo.mat'),'z','utc','tau','Fr','PRF','fc','vel','dc','Tp','Kr','startPulse','-v7');
fprintf('VH_READY %d\n',startPulse);
end
