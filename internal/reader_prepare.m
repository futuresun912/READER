function solve = reader_prepare(Xw,X,Y,o)
%READER_PREPARE Build the two fixed graph terms once for a training split.
% The returned solver is local to that split. Reuse only with the same
% p and sigma. The fixed graphs are never included in a prediction model.
gram = [];
Ly = [];
if o.beta>0
    L = reader_graph(Xw,o.p,'heat',o.sigma);
    gram = Xw'*(L*Xw);
end
if o.gamma>0, Ly = reader_graph(Y',o.p,'cosine'); end
solve = @(options) update(X,Y,gram,Ly,options);
end

function [idF,stats] = update(X,Y,gram,Ly,o)
[n,d] = size(X);
if o.beta>0
    G = o.beta*gram;
    G = (G+G')/2;
end
if o.gamma>0
    T = o.gamma*Ly;
    [W,start] = initial(X,Y,o);
    XW = X*W;
else
    V = full(Y');
    start = 'fixed labels';
    if ~isempty(o.W0) || ~strcmp(o.init,'random')
        error('READER:FixedLabels','With gamma=0 there is no initial W in the updates.');
    end
end

% Without the graph penalty, a wide system can be solved in sample space.
dual = o.beta==0 && d>n;
h = ones(n,1);
g = ones(d,1);
values = zeros(o.maxIt,1);
orders = zeros(d,numel(o.checkpoints));
saved = 0;
status = 'maxIter';
% Fixed-budget rank-only calls need no intermediate objective products.
trackObjective = nargout>1 || o.epsIt>0 || ~isempty(o.stopFcn);
for it = 1:o.maxIt
    if o.gamma>0
        V = (T+spdiags(h,0,n,n)) \ bsxfun(@times,h,XW);
    end
    penalty = o.alpha^2*g;
    if dual
        % Woodbury identity for (X' H X + D) W = X' H V.
        Z = bsxfun(@rdivide,X,penalty');
        A = Z*X';
        A = (A+A')/2;
        A(1:n+1:end) = A(1:n+1:end) + (1./h)';
        W = Z'*(A\V);
    else
        Z = bsxfun(@times,X,sqrt(h));
        A = Z'*Z;
        if o.beta>0, A = A+G; end
        A(1:d+1:end) = A(1:d+1:end)+penalty';
        W = A \ (X'*bsxfun(@times,h,V));
    end
    XW = X*W;
    residual = sum((XW-V).^2,2);
    norm2 = sum(W.^2,2);
    projected = o.alpha^2*norm2;
    h = 0.5./sqrt(residual+eps);
    g = 0.5./sqrt(projected+eps);
    if ~trackObjective && it<o.maxIt
        if any(~isfinite(residual)) || any(~isfinite(projected))
            error('READER:Numerics','Nonfinite row norm. Check the feature scales and penalties.');
        end
        continue
    end
    value = sum(sqrt(residual))+sum(sqrt(projected));
    if o.beta>0, value = value+sum(sum(W.*(G*W))); end
    if o.gamma>0, value = value+sum(sum(V.*(T*V))); end
    if ~isfinite(value)
        error('READER:Numerics','Nonfinite objective. Check the feature scales and penalties.');
    end
    values(it) = value;
    if saved<numel(o.checkpoints) && o.checkpoints(saved+1)==it
        saved = saved+1;
        [~,orders(:,saved)] = sort(norm2,'descend');
        if it<o.maxIt && ~isempty(o.stopFcn)
            stop = o.stopFcn(orders(:,saved),it);
            validateattributes(stop,{'logical'},{'scalar'});
            if stop, status = 'validation'; break; end
        end
    end
    if it>1 && abs(value-values(it-1)) < o.epsIt*max(1,abs(values(it-1)))
        status = 'converged';
        break
    end
end
[~,idF] = sort(norm2,'descend');
if nargout>1
    stats = struct('iterations',it,'status',status,'objective',values(1:it), ...
        'scores',sqrt(norm2),'W',W,'V',V,'initialization',start, ...
        'checkpoints',o.checkpoints(1:saved),'orders',orders(:,1:saved),'dual',dual);
    % All terms are nonnegative and vanish together at W = V = 0
    % when V is free. With fixed labels, this argument no longer applies.
    stats.relaxedGap = [];
    if o.gamma>0, stats.relaxedGap = value; end
end
if o.verbose
    fprintf('READER %s after %d updates, objective %.8g\n',status,it,value);
end
end

function [W,start] = initial(X,Y,o)
d = size(X,2);
k = o.rank;
if ~isempty(o.W0)
    validateattributes(o.W0,{'numeric'},{'real','finite','size',[d k]});
    W = full(double(o.W0));
    start = 'provided';
    return
end
start = validatestring(o.init,{'random','ridge','lasso'});
if ~strcmp(start,'random')
    % Project the centered training labels into k dimensions.
    y = full(Y');
    y = bsxfun(@minus,y,mean(y,1));
    [~,~,P] = svd(y,'econ');
    response = zeros(size(y,1),k);
    q = min(size(P,2),k);
    response(:,1:q) = y*P(:,1:q);
    W = reader_proxy(X,response,start,o.ridgeScale);
    if any(W(:)), return; end
    start = 'random fallback';
end
if ~isempty(o.seed)
    state = rng;
    cleanup = onCleanup(@() rng(state)); %#ok<NASGU>
    rng(o.seed,'twister');
end
W = rand(d,k);
end
