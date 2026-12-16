function [result,alpha]=group_entropy(X)
% B-group entropy objective, adapted to azimuth rows and signed quadratic errors.
v=X.'; n=size(v,2); w=2*pi*(-n/2:n/2-1)/n;
f=@(a)compute_entropy(v,a,w);
grid=-2.5:.25:2.5;
[~,j]=min(arrayfun(@(a)f([a 0]),grid));
alpha=fminsearch(f,[grid(j) 0],optimset('Display','off','MaxIter',120,'TolX',1e-6));
phi=alpha(1)*w.^2+alpha(2)*w.^3;
result=ifft(fft(v,[],2).*exp(-1i*ifftshift(phi)),[],2).';
end
function ent = compute_entropy(img, alpha, w)
    phi = alpha(1) * (w.^2) + alpha(2) * (w.^3);
    Img_F = fftshift(fft(ifftshift(img, 2), [], 2), 2);
    Img_F_comp = Img_F .* exp(-1i * phi);
    img_comp = fftshift(ifft(ifftshift(Img_F_comp, 2), [], 2), 2);

    amp = abs(img_comp);                   % Nrg × Naz
    bin_energy = sum(amp, 2);              % 每个距离 bin 的能量 (Nrg×1)
    total_energy = sum(bin_energy) + eps;  % 总能量
    p = amp ./ (bin_energy + 1e-12);       % 每个距离 bin 内归一化为分布
    H_bin = -sum(p .* log2(p + 1e-12), 2); % 每个 bin 的熵 (Nrg×1)
    ent = sum((bin_energy / total_energy) .* H_bin);  % 能量加权平均
end
