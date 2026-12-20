function [pred,scores,stats,model] = BR(X,Y,Xtest,opts)
%BR Binary relevance using one linear squared-hinge SVM per label.
%   [pred,scores,stats] = BR(X,Y,Xtest,opts) takes samples in rows of X
%   and Xtest. Y, pred and scores have labels in rows. Y can use 0/1 or
%   -1/+1. A positive score predicts +1. A constant label predicts the
%   observed class, with a fixed score of +1 or -1. A fourth output
%   returns the native linear coefficients and intercepts for inference.
%
%   opts.C           Positive loss multiplier (default 1).
%   opts.classPower  Inverse class frequency exponent in [0,1] (default 0).
%                    Each label's training weights have mean one.
%   opts.backend     'native' (default) needs no toolbox. 'liblinear'
%                    uses libtrain and libpredict on the search path.
%
%   Both solve 0.5*||w||^2 + C*sum_i a_i * max(0,1-y_i*[x_i,1]*w)^2,
%   including a regularized bias. stats.iterations, stats.converged and
%   stats.objective describe native fits. NaN denotes unavailable values.

if nargin < 4, opts = struct(); end
if ~isstruct(opts) || ~isscalar(opts) || ...
        ~isempty(setdiff(fieldnames(opts),{'backend','C','classPower'}))
    error('BR:Options','BR accepts only backend, C and classPower.');
end
if ~isfield(opts,'backend'), opts.backend = 'native'; end
if ~isfield(opts,'C'), opts.C = 1; end
if ~isfield(opts,'classPower'), opts.classPower = 0; end
validateattributes(opts.C,{'numeric'},{'real','finite','positive','scalar'});
validateattributes(opts.classPower,{'numeric'},{'real','finite','scalar','>=',0,'<=',1});
C = double(opts.C);
power = double(opts.classPower);
if ~((ischar(opts.backend) && isrow(opts.backend)) || ...
     (isstring(opts.backend) && isscalar(opts.backend))) || ...
     ~any(strcmp(opts.backend,{'native','liblinear'}))
    error('BR:Backend','Choose native or liblinear.');
end
native = strcmp(opts.backend,'native');
if nargout>3 && ~native
    error('BR:Backend','Request model coefficients with the native backend.');
end
X = features(X);
Xtest = features(Xtest);
[n,d] = size(X);
if isempty(X) || size(Xtest,2) ~= d
    error('BR:Features','Use nonempty training data with the same width as Xtest.');
end
if ~(isnumeric(Y) || islogical(Y)) || ~isreal(Y) || ~ismatrix(Y) || ...
        isempty(Y) || size(Y,2) ~= n
    error('BR:Labels','Supply one label column per training sample.');
end
Y = full(double(Y)).';
signed = any(Y(:)==-1);
if any(Y(:)~=1 & Y(:)~=-double(signed))
    error('BR:Labels','Use either 0/1 or -1/+1 targets.');
end
Y(Y==0) = -1;
q = size(Y,2);
count = sum(Y>0,1);
constant = count==0 | count==n;
scores = zeros(q,size(Xtest,1));
scores(constant,:) = repmat(Y(1,constant).',1,size(Xtest,1));
stats = struct('backend',char(opts.backend),'constant',constant.', ...
    'iterations',nan(q,1),'converged',nan(q,1),'objective',nan(q,1));
stats.iterations(constant) = 0;
stats.converged(constant) = 1;
fit = find(~constant);
if ~isempty(fit)
    if native
        % Binary indicator data can arrive as dense arrays. Use sparse
        % products when fewer than 5% of the entries are nonzero.
        if ~issparse(X) && min(n,d)>=32 && nnz(X)<numel(X)/20
            X = sparse(X);
        end
        X = [X ones(n,1)];
        % Small active sets can use the sample-space system even for
        % tall X. Cache its Gram matrix when many labels can share it.
        % The 2048-row limit caps the dense cache at 32 MiB.
        K = [];
        if n<=2048 && (n<=d || numel(fit)*d^2>=2*n^2)
            K = full(X*X.');
        end
        % The first unweighted Newton step is common to all labels.
        W = zeros(d+1,q);
        if power==0 && min(n,d+1)<=2048
            W(:,fit) = solveActive(X,Y(:,fit),2*C*ones(n,1),K,true(n,1));
        end
    else
        if ~exist('libtrain','file') || ~exist('libpredict','file')
            error('BR:Liblinear','Put libtrain and libpredict on the path or use native.');
        end
        X = sparse(X);
        Xtest = sparse(Xtest);
    end
    for j = fit
        y = Y(:,j);
        f = count(j)/n;
        a = [f,1-f].^(-power);
        a = a / ([f,1-f]*a.');
        if native
            c = C*(a(1)*(y>0) + a(2)*(y<0));
            [W(:,j),it,obj] = svm(X,y,c,K,W(:,j));
            stats.iterations(j) = it;
            stats.converged(j) = 1;
            stats.objective(j) = obj;
        else
            arg = sprintf('-s %d -B 1 -c %.17g -w1 %.17g -w-1 %.17g -q', ...
                1+(n>d),C,a(1),a(2));
            model = libtrain(y,X,arg);
            if size(Xtest,1)>0
                [~,~,val] = libpredict(zeros(size(Xtest,1),1),Xtest,model,'-q');
                scores(j,:) = model.Label(1)*val(:,1).';
            end
        end
    end
    if native
        scores(fit,:) = bsxfun(@plus,Xtest*W(1:d,fit),W(end,fit)).';
    end
end
if any(~isfinite(scores(:)))
    error('BR:Numerics','Nonfinite decision values. Check feature scaling and C.');
end
pred = double(scores > 0);
if signed, pred = 2*pred-1; end
if nargout>3
    if isempty(fit), W = zeros(d+1,q); end
    W(end,constant) = Y(1,constant);
    model = struct('weights',W(1:d,:),'bias',W(end,:),'signed',signed, ...
        'constant',constant,'seenPositive',count>0);
end
end

function X = features(X)
if ~(isnumeric(X) || islogical(X)) || ~ismatrix(X) || ~isreal(X)
    error('BR:Features','Expected a real numeric feature matrix.');
end
X = double(X);
if issparse(X), v = nonzeros(X); else, v = X(:); end
if any(~isfinite(v)), error('BR:Features','Features must be finite.'); end
end

function [w,it,obj] = svm(X,y,c,K,first)
% Damped Newton steps solve the local quadratic on margin violators.
w = zeros(size(X,2),1);
z = zeros(size(y));
obj = sum(c);
for it = 1:100
    active = y.*z < 1;
    if it==1 && any(first)
        next = first;
    else
        next = solveActive(X,y(active),2*c(active),K,active);
    end
    dw = next-w;
    dz = X*dw;
    % Minus the slope of the quadratic along its Newton direction.
    decrease = dw.'*dw + 2*c(active).'*(dz(active).^2);
    if ~isfinite(decrease), error('BR:Numerics','Check feature scaling and C.'); end
    if decrease <= 1e-14*max(obj,realmin), return; end
    step = 1;
    while true
        trial = w+step*dw;
        values = z+step*dz;
        cost = 0.5*(trial.'*trial) + c.'*(max(0,1-y.*values).^2);
        if cost <= obj-1e-4*step*decrease, break; end
        step = step/2;
        if step<eps, error('BR:Convergence','SVM line search failed.'); end
    end
    w = trial;
    z = values;
    obj = cost;
    if step==1 && all(active==(y.*z<1)), return; end
end
error('BR:Convergence','SVM did not converge in 100 iterations.');
end

function w = solveActive(X,Y,h,K,active)
% Solve (I + A'*diag(h)*A)*w = A'*diag(h)*Y. Cap dense system sizes.
rows = find(active);
A = X(rows,:);
[m,d] = size(A);
if m==0
    w = zeros(d,size(Y,2));
elseif m <= d && m <= 2048
    if isempty(K), H = full(A*A.'); else, H = K(rows,rows); end
    H(1:m+1:end) = H(1:m+1:end) + (1./h).';
    w = A.'*(H\Y);
elseif d <= 2048
    if all(h==h(1))
        % Avoid materializing a weighted feature matrix for equal costs.
        H = h(1)*full(A.'*A);
        rhs = A.'*(h(1)*Y);
    else
        B = bsxfun(@times,A,h);
        H = full(A.'*B);
        rhs = B.'*Y;
    end
    H(1:d+1:end) = H(1:d+1:end)+1;
    w = H\rhs;
else
    op = @(v) v+A.'*(h.*(A*v));
    diagH = 1 + (A.^2).'*h;
    [w,flag] = pcg(op,A.'*(h.*Y),1e-10,1000,@(v) v./diagH);
    if flag~=0, error('BR:Convergence','SVM linear solve failed.'); end
end
end
