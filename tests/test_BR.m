function test_BR(useLiblinear)
%TEST_BR Check optimality, label encoding, constant classes and batch invariance.
% Pass true to also test the optional libtrain/libpredict installation.
if nargin<1, useLiblinear = false; end
X = [-5 1; 1 -1; -1 0; 2 2; 0 1; 4 -1; 0 0; -2 -2];
Y = [0 1 0 1 0 1 0 0; 1 1 0 0 0 1 1 1; ones(1,8); zeros(1,8)];
Z = [1 0; 0 1; 0 0; -5 1; 2 -3];
[p,z,s] = BR(X,Y,Z);
assert(isequal(size(p),[4 5]) && isequal(p,double(z>0)));
assert(all(z(3,:)==1) && all(z(4,:)==-1));
assert(isequal(s.constant,[false;false;true;true]) && all(s.converged));
assert(all(s.iterations(3:4)==0));
[pm,zm] = BR(sparse(X),sparse(2*Y-1),sparse(Z));
assert(isequal(pm,2*p-1) && max(abs(z(:)-zm(:)))<1e-10);
[p1,z1] = BR(single(X),logical(Y),Z(1,:));
assert(isequal(p1,p(:,1)) && max(abs(z1-z(:,1)))<1e-10);
assert(isequal(size(BR(X,Y,zeros(0,2))),[4 0]));

% With no signal except the bias, b=2*C*sum(y)/(1+2*C*n).
[p0,z0] = BR(zeros(3,1),[1 0 1],0);
assert(p0==1 && abs(z0-2/7)<1e-12);
[p0,z0] = BR(zeros(2,1),[1 0],0);
assert(p0==0 && z0==0);

% Check both primal and sample-space solves, including rank deficiency.
for A = {X, [X X X X zeros(8,1)]}
    for power = [0 .65 1]
        opts = struct('C',.7,'classPower',power);
        checkOptimality(A{1},Y(1:2,:),opts);
    end
end
% Tall, low-density data exercise the sparse path and shared Gram cache.
% A single label uses the same solver without the cache.
rows = (1:72)';
A = full(sparse(rows,mod(7*rows,40)+1,1+double(rows>40),72,52));
labels = mod((1:8)'*(1:72),19)<3;
for power = [0 .5]
    opts = struct('C',1.3,'classPower',power);
    checkOptimality(A,labels,opts);
    [~,joint] = BR(A,labels,A,opts);
    if power==0
        assert(sum((2*labels(1,:)-1).*joint(1,:)<1) < size(A,2));
    end
    [~,singleLabel] = BR(sparse(A),labels(1,:),A,opts);
    assert(max(abs(joint(1,:)-singleLabel))<1e-9);
end
% A sparse system beyond the direct solve cutoff has a closed form.
[p0,z0] = BR(speye(2050),mod(1:2050,2),speye(5,2050));
assert(isequal(p0,[1 0 1 0 1]) && max(abs(abs(z0)-2/3))<1e-9);

reject(@() BR(X,Y(1:3,1:6),Z));
reject(@() BR(X,[1 0 -1 0 0 1 1 1],Z));
reject(@() BR(X,Y,NaN(1,2)));
reject(@() BR(X,Y,Z(:,1)));
reject(@() BR(X,Y,Z,struct('C',0)));
reject(@() BR(X,Y,Z,struct('classPower',1.01)));
reject(@() BR(X,Y,Z,struct('backend','missing')));
if useLiblinear
    [~,v] = BR(X,Y,Z,struct('backend','liblinear'));
    assert(max(abs(v(:)-z(:)))<0.1);
end
disp('Binary relevance tests passed.');
end

function checkOptimality(X,Y,opts)
% Recover the bias and linear coefficients by evaluating the basis vectors.
[n,d] = size(X);
[~,s,st] = BR(X,Y,[eye(d); zeros(1,d)],opts);
A = [X ones(n,1)];
for j = 1:size(Y,1)
    y = 2*Y(j,:).'-1;
    w = [s(j,1:d).'-s(j,end);s(j,end)];
    weights = sum(bsxfun(@eq,y,y.'),2).^(-opts.classPower);
    c = opts.C*weights/mean(weights);
    residual = max(1-y.*(A*w),0);
    gradient = w-2*A.'*(c.*y.*residual);
    objective = .5*(w.'*w)+c.'*(residual.^2);
    assert(norm(gradient)<1e-7 && abs(st.objective(j)-objective)<1e-10);
end
end

function reject(run)
try
    run();
catch
    return
end
error('test_BR:Validation','Expected invalid input to fail.');
end
