function W = reader_proxy(X,R,kind,ridgeScale)
%READER_PROXY Training-only ridge or approximate lasso initialization.
[n,d] = size(X);
energy = full(sum(sum(X.^2)));
W = zeros(d,size(R,2));
if energy==0, return; end
if strcmp(kind,'ridge')
    if nargin<4, ridgeScale = 0.1; end
    validateattributes(ridgeScale,{'numeric'},{'real','scalar','positive','finite'});
    lambda = full(double(ridgeScale))*energy/min(n,d);
    if ~isfinite(lambda) || lambda==0
        error('READER:RidgeScale','Rescale the design or the ridge penalty.');
    end
    if n<d
        W = X'*((X*X'+lambda*speye(n))\R);
    else
        W = (X'*X+lambda*speye(d))\(X'*R);
    end
elseif strcmp(kind,'lasso')
    % FISTA for half squared error plus an entrywise L1 penalty.
    % The Frobenius bound is safe even for rank-deficient X.
    grad = X'*R;
    cut = 0.03*max(abs(grad(:)))/energy;
    Z = W;
    a = 1;
    for j = 1:32
        prev = W;
        B = Z+X'*(R-X*Z)/energy;
        W = sign(B).*max(abs(B)-cut,0);
        b = (1+sqrt(1+4*a^2))/2;
        Z = W+(a-1)/b*(W-prev);
        a = b;
    end
else
    error('READER:Proxy','Choose ridge or lasso.');
end
end
