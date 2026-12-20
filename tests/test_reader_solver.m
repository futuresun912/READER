function test_reader_solver()
%TEST_READER_SOLVER Compare Algorithm 2 with explicit dense IRLS updates.
old = rng;
cleanup = onCleanup(@() rng(old)); %#ok<NASGU>
rng(137,'twister');
Y = [1 1 0 1 0 0 1; 1 0 0 0 1 0 1; 0 1 1 0 1 0 0; 0 0 0 1 1 0 1];
n = size(Y,2);
for d = [5 12]
    Xw = rand(n+6,d);
    X = Xw(1:n,:);
    for beta = [0 0.19]
        for gamma = [0 0.73]
            o = struct('alpha',0.8,'beta',beta,'gamma',gamma,'k',0.5,'p',3, ...
                'sigma',1.2,'maxIt',4,'epsIt',0,'checkpoints',[1;3;4],'W0',[]);
            if gamma > 0
                o.W0 = rand(d,2)-0.5;
                o.init = 'ridge'; % Explicit coefficients take precedence.
            end
            [W,V,history,ranks] = reference(Xw,X,Y,o);
            % The rank-only fixed budget skips intermediate diagnostics.
            assert(isequal(READER(Xw,X,Y,o),ranks(:,end)));
            for useSparse = [false true]
                if useSparse
                    [order,s] = READER(sparse(Xw),sparse(X),sparse(Y),o);
                else
                    [order,s] = READER(Xw,X,Y,o);
                end
                assert(s.dual == (d>n && beta==0));
                assert(s.iterations==o.maxIt && strcmp(s.status,'maxIter'));
                closeTo(s.W,W);
                closeTo(s.V,V);
                closeTo(s.scores,sqrt(sum(W.^2,2)));
                closeTo(s.objective,history);
                assert(all(diff(s.objective)<=1e-10));
                assert(isequal(s.checkpoints,[1 3 4]));
                assert(isequal(s.orders,ranks(:,s.checkpoints)));
                assert(isequal(order,ranks(:,end)) && isequal(sort(order),(1:d)'));
                if gamma > 0
                    assert(strcmp(s.initialization,'provided'));
                else
                    assert(strcmp(s.initialization,'fixed labels') && isequal(s.V,Y'));
                end
            end
        end
    end
    checkStarts(Xw,X,Y);
end

% A zero design yields tied features, a zero objective and finite weights.
Z = zeros(7,4);
o = struct('seed',3,'maxIt',5,'checkpoints',[1 2 3 5]);
[order,s] = READER(Z,Z,true(1,7),o);
assert(size(s.W,2)==1 && isequal(order,(1:4)'));
assert(strcmp(s.status,'converged') && s.iterations==2);
assert(isequal(s.objective,[0;0]) && isequal(s.checkpoints,[1 2]));
assert(isequal(s.orders,[order order]));
o.epsIt = 0;
[~,s] = READER(Z,Z,true(1,7),o);
assert(s.iterations==5 && strcmp(s.status,'maxIter') && all(s.objective==0));
o = struct('maxIt',1,'gamma',0,'beta',0);
[~,s] = READER([2 0],[2 0],true,o);
closeTo(s.W,[0.4;0]);
assert(s.iterations==1 && isempty(s.orders) && isempty(s.checkpoints));

% Input checks cover incompatible layouts and unsupported stopping choices.
invalid = {struct('alpha',0),struct('beta',-1),struct('gamma',NaN), ...
    struct('k',1.1),struct('maxIt',0),struct('epsIt',-1),struct('seed',-1), ...
    struct('W0',zeros(d+1,1)),struct('init','unknown'), ...
    struct('gamma',0,'init','ridge'),struct('gamma',0,'W0',ones(d,1)), ...
    struct('checkpoints',[1 1]),struct('checkpoints',[2 1]), ...
    struct('checkpoints',0),struct('checkpoints',2,'maxIt',1)};
for i = 1:numel(invalid)
    mustFail(@() READER(Xw,X,Y,invalid{i}));
end
mustFail(@() READER(Xw(:,2:end),X,Y));
mustFail(@() READER(Xw,X,Y'));
mustFail(@() READER(Xw,X,NaN(size(Y))));
mustFail(@() READER(X(1:end-1,:),X,Y));
disp('READER Algorithm 2 tests passed.');
end

function [W,V,history,ranks] = reference(Xw,X,Y,o)
% Build the full weighted normal equations even for the wide dual case.
[n,d] = size(X);
[Lx,~,Sx] = reader_graph(Xw,o.p,'heat',o.sigma);
[Ly,~,Sy] = reader_graph(Y',o.p,'cosine');
G = o.beta*Xw'*full(Lx)*Xw;
H = eye(n+d);
W = o.W0;
history = zeros(o.maxIt,1);
ranks = zeros(d,o.maxIt);
for i = 1:o.maxIt
    Hn = H(1:n,1:n);
    Hm = H(n+1:end,n+1:end);
    if o.gamma > 0
        V = (Hn+o.gamma*full(Ly)) \ (Hn*X*W);
    else
        V = Y';
    end
    W = (X'*Hn*X+o.alpha^2*Hm+G) \ (X'*Hn*V);
    R = [X*W-V; o.alpha*W];
    H = diag(0.5./sqrt(sum(R.^2,2)+eps));
    history(i) = sum(sqrt(sum(R.^2,2))) + ...
        o.beta*edgeCost(Sx,Xw*W) + o.gamma*edgeCost(Sy,V);
    [~,ranks(:,i)] = sort(sum(W.^2,2),'descend');
end
end

function cost = edgeCost(S,Z)
% Sum undirected edges once to check both graph terms independently.
[a,b,w] = find(triu(S,1));
cost = sum(w.*sum((Z(a,:)-Z(b,:)).^2,2));
end

function checkStarts(Xw,X,Y)
[n,d] = size(X);
o = struct('maxIt',1,'k',0.5,'seed',91);
before = rng;
[~,seeded] = READER(Xw,X,Y,o);
assert(isequal(before,rng) && strcmp(seeded.initialization,'random'));
rng(o.seed,'twister');
W0 = rand(d,2);
after = rng;
rng(o.seed,'twister');
o.seed = [];
[~,unseeded] = READER(Xw,X,Y,o);
assert(isequal(after,rng));
o.W0 = W0;
[~,given] = READER(Xw,X,Y,o);
closeTo(seeded.W,given.W);
closeTo(unseeded.W,given.W);

% A primal ridge solve also checks the wide proxy's sample-space solve.
R = bsxfun(@minus,Y',mean(Y',1));
lambda = 0.1*sum(X(:).^2)/min(n,d);
closeTo(reader_proxy(X,R,'ridge'),(X'*X+lambda*eye(d))\(X'*R));
% For one active unit feature the lasso solution is soft thresholding.
closeTo(reader_proxy([1 0;0 0],[1 -0.2 0.01;0 0 0],'lasso'), ...
    [0.97 -0.17 0;0 0 0]);
% Rebuild the first two centered label components by eigendecomposition.
% Their signs can differ from SVD, but projection row norms must agree.
[P,D] = eig(R'*R);
[~,idx] = sort(diag(D),'descend');
response = R*P(:,idx(1:2));
for init = {'ridge','lasso'}
    o = struct('init',init{1},'seed',91,'maxIt',1,'k',0.5);
    before = rng;
    [~,s] = READER(Xw,X,logical(Y),o);
    assert(strcmp(s.initialization,init{1}) && norm(s.W,'fro')>0);
    explicit = o;
    explicit.W0 = reader_proxy(X,response,init{1});
    [~,expected] = READER(Xw,X,Y,explicit);
    closeTo(s.scores,expected.scores);
    closeTo(s.objective,expected.objective);
    [~,fallback] = READER(Xw,X,ones(size(Y)),o);
    assert(strcmp(fallback.initialization,'random fallback') && isequal(before,rng));
    o.init = 'random';
    [~,cold] = READER(Xw,X,ones(size(Y)),o);
    closeTo(cold.W,fallback.W);
end
end

function closeTo(a,b)
assert(isequal(size(a),size(b)) && norm(a-b,'fro')<=1e-9*max(1,norm(b,'fro')));
end

function mustFail(call)
try
    call();
catch
    return
end
error('test:MissingError','Expected invalid solver arguments to fail.');
end
