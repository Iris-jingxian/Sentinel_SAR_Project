function Y = SL_lin_sva2d(X, step, order)
%LIN_SVA2D Complex joint-weight SVA for integer oversampling.
% X: complex image, step=[row,col] in samples (integer, >=1).
% order: [2 1] means columns then rows. No wrap; border pixels unchanged
% in the corresponding pass. Assumes centered rectangular spectrum and
% shift matching one reciprocal bandwidth. Not general fractional SVA.
if nargin < 2, step = [1 1]; end
if nargin < 3, order = [2 1]; end
validateattributes(X, {'single','double'}, {'2d','nonempty','finite'});
validateattributes(step, {'numeric'}, {'vector','numel',2,'integer','positive'});
assert(isequal(sort(order(:))',[1 2]), 'order must contain 1 and 2.');
Y = X;
for dim = order(:)'
    k = step(dim);
    assert(size(Y,dim)>2*k,'Image too small for shift.');
    if dim == 2
        Y = pass_rows(Y.',k).';
    else
        Y = pass_rows(Y,k);
    end
end
end
function B = pass_rows(A,k)
B = A;
idx = (1+k):(size(A,1)-k);
z = A(idx,:);
s = A(idx-k,:) + A(idx+k,:);
% Scale cancels in weight; guard exact/near zero denominator.
den = abs(s).^2;
w = zeros(size(den),'like',den);
valid = den > 0;
w(valid) = -real(conj(s(valid)).*z(valid))./den(valid);
w = max(0,min(0.5,w));
B(idx,:) = z+w.*s;
end
