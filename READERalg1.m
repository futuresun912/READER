function [idF,stats] = READERalg1(Xw,X,Y,opts)
%READERALG1 Feature ranking by Algorithm 1 of Sun, Kudo and Kimura (2017).
%   idF = READERalg1(Xw,X,Y,opts) uses the same data layout as READER.
%   Xw contains all training samples, X the labeled rows and Y one column
%   per labeled sample. Feature indices are ordered by decreasing row norm.
%
%   [idF,stats] also returns W, V, scores, objective, iterations and status.
%   This solver uses the joint constraint U'*E*U = I of Eq. (13), with
%   U = [W; V]. Both graphs contribute degrees to E, even at zero penalty.
%   stats.normalization reports Frobenius residuals for the joint constraint
%   and both separate constraints from Eq. (7). They differ in general.
%   The requested number of directions must fit the numerical rank of E.
%   The generalized eigenproblem is larger than the systems in READER.

scope = setup_READER('core'); %#ok<NASGU>
if nargin < 4, opts = struct(); end
[Xw,X,Y,o] = reader_options(Xw,X,Y,opts);
[N,m] = size(Xw);
n = size(X,1);
[Lx,dx] = reader_graph(Xw,o.p,'heat',o.sigma);
[Ly,dy] = reader_graph(Y',o.p,'cosine');
XDX = Xw' * (spdiags(dx,0,N,N)*Xw);
E = blkdiag(symmetric(XDX),spdiags(dy,0,n,n));
if o.rank > nnz(diag(E)>0)
    error('READER:ConstraintRank','Too few nonzero degrees for the requested rank.');
end
% Avoid sparse factorization overhead for a dense leading block.
if nnz(E) > numel(E)/3, E = full(E); end
XLX = o.beta * symmetric(Xw' * (Lx*Xw));
gLy = o.gamma * Ly;

% Assemble F = A'*H*A + B by blocks. Only the diagonal weights vary.
h = ones(n+m,1);
objective = zeros(o.maxIt,1);
status = 'maxIter';
for t = 1:o.maxIt
    Hn = spdiags(h(1:n),0,n,n);
    Hm = spdiags(o.alpha^2*h(n+1:end),0,m,m);
    HX = Hn*X;
    C = symmetric(X'*HX) + Hm + XLX;
    F = [C, -HX'; -HX, Hn+gLy];
    if ~issparse(E), F = full(F); end
    U = leadingDirections(E,F,o.rank);
    W = U(1:m,:);
    V = U(m+1:end,:);

    r2 = [sum((X*W-V).^2,2); o.alpha^2*sum(W.^2,2)];
    objective(t) = sum(sqrt(r2)) + sum(sum(W.*(XLX*W))) + sum(sum(V.*(gLy*V)));
    if ~isfinite(objective(t))
        error('READER:Numerics','Nonfinite Algorithm 1 objective. Check input scaling.');
    end
    if t > 1 && abs(objective(t)-objective(t-1)) < o.epsIt*max(1,objective(t-1))
        status = 'converged';
        break
    end
    h = 0.5 ./ sqrt(r2 + eps);
end
scores2 = sum(W.^2,2);
[~,idF] = sort(scores2,'descend');
if nargout > 1
    stats = struct('iterations',t,'objective',objective(1:t),'status',status, ...
        'scores',sqrt(scores2),'W',W,'V',V);
    % The two separate Gram matrices sum to the joint Gram matrix.
    Z = Xw*W;
    featureGram = Z' * bsxfun(@times,dx,Z);
    labelGram = V' * bsxfun(@times,dy,V);
    I = eye(o.rank);
    stats.normalization = struct('joint',norm(featureGram+labelGram-I,'fro'), ...
        'features',norm(featureGram-I,'fro'),'labels',norm(labelGram-I,'fro'));
end
if o.verbose
    fprintf('READERalg1 %s after %d updates, objective %.8g\n',status,t,objective(t));
end
end

function U = leadingDirections(E,F,k)
% Eq. (15) uses the largest positive generalized eigenvalues of (E,F).
% E can be singular. F is positive definite for alpha > 0 and positive H.
d = size(E,1);
if d <= 96 || 3*k >= d
    [U,D] = eig(full(E),full(F));
else
    % A fixed, nonsymmetric starting vector avoids consuming caller RNG.
    options = struct('v0',sin(sqrt(2)*(1:d)'),'tol',1e-10,'disp',0);
    [U,D,flag] = eigs(E,F,k,'lm',options);
    if flag ~= 0
        error('READER:Eigensolver','Algorithm 1 failed to resolve the leading directions.');
    end
end
[values,order] = sort(diag(D),'descend');
if ~isreal(U) || ~isreal(values) || ~all(isfinite(values(1:k))) || ...
        values(k) <= d*eps(values(1))
    error('READER:ConstraintRank','Reduce the requested rank or check the graph degrees.');
end
U = U(:,order(1:k));
% Generalized eigenvectors may be F-normalized. The IRLS weights depend on
% their scale, so enforce the E inner product before updating the weights.
[R,flag] = chol(symmetric(U'*(E*U)));
if flag ~= 0
    error('READER:ConstraintRank','The selected directions are dependent in the E metric.');
end
U = U/R;
[~,pivot] = max(abs(U),[],1);
U = bsxfun(@times,U,sign(U(pivot+(0:k-1)*d)));
end

function A = symmetric(A)
A = (A + A')/2;
end
