function test_reader_alg1()
%TEST_READER_ALG1 Check against the explicit problem in Eqs. (9) and (15).
old = rng;
cleanup = onCleanup(@() rng(old)); %#ok<NASGU>
rng(19,'twister');
o = struct('alpha',0.7,'beta',0.2,'gamma',0.4,'k',0.5,'p',4, ...
    'sigma',1.1,'maxIt',1,'epsIt',0);
Xw = rand(23,7);
X = Xw(1:13,:);
Y = double(rand(4,13) > 0.4);
[ranking,s] = READERalg1(Xw,X,Y,o);
assert(s.iterations == 1 && strcmp(s.status,'maxIter'));
checkFirstUpdate(Xw,X,Y,o,s);
assert(isequal(sort(ranking),(1:size(X,2))'));
assert(all(diff(s.scores(ranking)) <= 0));

o.maxIt = 6;
[~,s] = READERalg1(Xw,X,Y,o);
assert(s.iterations == o.maxIt && numel(s.objective) == o.maxIt);
assert(all(diff(s.objective) <= 1e-9));
[~,z] = READERalg1(sparse(Xw),sparse(X),sparse(Y),o);
assert(norm(s.scores-z.scores,inf) < 1e-8);
assert(norm(s.objective-z.objective,inf) < 1e-8);
o.epsIt = 1e5;
[~,s] = READERalg1(Xw,X,Y,o);
assert(s.iterations == 2 && strcmp(s.status,'converged'));

% Exercise partial eigendecomposition, including a singular E matrix.
o.maxIt = 1;
Xw = rand(120,17);
Xw(:,end) = 0;
X = Xw(1:90,:);
Y = double(rand(4,90) > 0.5);
[~,s] = READERalg1(Xw,X,Y,o);
checkFirstUpdate(Xw,X,Y,o,s);
o.beta = 0;
o.gamma = 0;
[~,z] = READERalg1(Xw,X,Y,o);
checkFirstUpdate(Xw,X,Y,o,z);

% Zero degree everywhere makes the joint normalization impossible.
try
    READERalg1(zeros(4,3),zeros(3,3),eye(3),o);
    error('test:MissingError','Expected an infeasible constraint to be rejected.');
catch err
    assert(strcmp(err.identifier,'READER:ConstraintRank'));
end
disp('READER Algorithm 1 tests passed.');
end

function checkFirstUpdate(Xw,X,Y,o,s)
[n,m] = size(X);
k = round(o.k*size(Y,1));
[Lx,dx] = reader_graph(Xw,o.p,'heat',o.sigma);
[Ly,dy] = reader_graph(Y',o.p,'cosine');
A = [X,-eye(n); o.alpha*eye(m),zeros(m,n)];
B = blkdiag(o.beta*Xw'*full(Lx)*Xw,o.gamma*full(Ly));
E = blkdiag(Xw'*diag(dx)*Xw,diag(dy));
F = A'*A+B;
F = (F+F')/2;
E = (E+E')/2;
U = [s.W;s.V];
assert(norm(U'*E*U-eye(k),'fro') < 1e-8);
lambda = sort(eig(E,F),'descend');
residual = E*U - F*U*diag(lambda(1:k));
assert(norm(residual,'fro') <= 1e-7*max(1,norm(E*U,'fro')));
value = sum(sqrt(sum((A*U).^2,2))) + trace(U'*B*U);
assert(abs(s.objective(1)-value) <= 1e-9*max(1,abs(value)));
assert(norm(s.scores-sqrt(sum(s.W.^2,2)),inf) < 1e-12);
end
