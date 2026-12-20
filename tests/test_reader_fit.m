function test_reader_fit(withOptuna)
%TEST_READER_FIT Check split boundaries, model replay and degenerate labels.
if nargin<1, withOptuna = false; end
truth = [1 0 1;0 0 0];
guess = [1 1 0;0 0 0];
assert(isequal(Evaluation(guess,truth),[.25;.5]));
assert(Macro_F1(truth,guess)==.25 && Micro_F1(truth,guess)==.5);
assert(isequal(Evaluation(zeros(2,2),zeros(2,2)),[0;0]));
assert(isequal(Evaluation(-ones(size(truth)),truth),[0;0]));
mustFail(@() Evaluation(guess,truth'));
mustFail(@() Evaluation(guess,[1 0 NaN;0 0 1]));

old = rng;
restore = onCleanup(@() rng(old)); %#ok<NASGU>
rng(35,'twister');
X = rand(32,9);
X(2,:) = X(1,:);
X(:,end) = 0;
Y = double([X(:,1:3)>.5 true(32,1) false(32,1)])';
U = rand(17,9);
T = rand(10,9);
opt = struct('seed',12,'dim',0.5,'search',true);
if withOptuna, opt.trials = 4; end
state = rng;
before = path;
[m,r] = READER_fit(X,Y,U,opt);
assert(isequal(state,rng) && strcmp(path,before));
assert(isequal(sort([r.training;r.validation]),(1:32)'));
assert(isempty(intersect(X(r.training,:),X(r.validation,:),'rows')));
assert(numel(m.columns)==5 && numel(unique(m.columns))==5);
assert(numel(r.ranks)==4+4*double(withOptuna));
assert(r.totalSteps==sum(arrayfun(@(s) s.options.maxIt,r.ranks))+r.refitSteps);
assert(r.svmFits==numel(r.ranks)+numel(r.classifiers));
[~,idx] = max([r.ranks.quality]);
assert(idx==r.bestRank);
[~,idx] = max([r.classifiers.quality]);
assert(idx==r.bestClassifier);
if withOptuna
    assert(isequal(r.history,[r.ranks(5:end).quality]));
end
% Rank search always evaluates the raw, uncalibrated classifier.
assert(all([r.ranks.threshold]==0) && ~any([r.ranks.atLeastOne]));
% Replay every inner ranking without the shared graph.
a = r.training;
v = r.validation;
for i = 1:numel(r.ranks)
    cfg = r.ranks(i);
    rank = READER([X(a,:);U],X(a,:),Y(:,a),cfg.options);
    f = rank(1:5);
    [~,score] = BR(X(a,f),Y(:,a),X(v,f));
    p = reader_decide(score,cfg.threshold,cfg.atLeastOne,any(Y(:,a)>0,2));
    assert(isequal(Evaluation(p,Y(:,v)),cfg.f1));
end
rank = READER([X;U],X,Y,m.ranking);
assert(isequal(m.columns,rank(1:5)));
[p,s] = READER_predict(m,T);
assert(all(p(4,:)==1) && all(p(5,:)==0));
assert(isequal(p(:,2),READER_predict(m,T(2,:))));
assert(isequal(size(READER_predict(m,zeros(0,9))),[5 0]));
[Z,map] = reader_transform(X(:,m.columns),m.transform.kind);
[~,direct] = BR(Z,Y,reader_transform(T(:,m.columns),map),m.svm);
assert(norm(direct-s,'fro')<1e-9);
assert(isequal(p,reader_decide(direct,m.threshold,m.atLeastOne,any(Y>0,2))));
assert(isequal(reader_decide([-1;-1],0,true,[false;true]),[0;1]));
assert(isequal(reader_decide([-1;-1],0,true,[false;false]),[0;0]));
[plain,report] = READER_fit(X,Y,U,struct('seed',12));
[order,cfg] = READER_select(X,Y,U,12);
assert(isequal(report.order,order) && isequal(plain.ranking,cfg));
assert(isequal(plain.columns,order(1:numel(plain.columns))));
assert(numel(report.ranks)==1 && report.totalSteps==4);
assert(isequal(order,READER_select(sparse(X),sparse(2*Y-1),sparse(U),12)));
assert(isequal(order,READER([X;U],X,2*Y-1,cfg)));
signed = READER_fit(X,2*Y-1,U,struct('seed',12));
assert(isequal(READER_predict(signed,T),2*READER_predict(plain,T)-1));
% Duplicating validation rows in U cannot affect inner selection.
copy = X(report.validation(1),:);
[~,rep] = READER_fit(X,Y,[U;copy;copy],struct('seed',12));
assert(isequal(rep.excludedUnlabeled(:),[18;19]));
assert(isequal(rep.ranks,report.ranks) && isequal(rep.classifiers,report.classifiers));
assert(isequal(reader_decide([0 1;0 -1],[-.5;.5],false,[true;true]),[1 1;0 0]));
bad = plain;
bad.classifier.weights(:) = realmax;
bad.transform = struct('kind','raw');
mustFail(@() READER_predict(bad,2*ones(1,size(X,2))));
mustFail(@() READER_fit(X,Y,zeros(10,0)));
mustFail(@() READER_select(X,Y,NaN(size(U))));
mustFail(@() READER_select(X,[-ones(1,32);Y],U));
mustFail(@() READER_select(X,Y,U,-1));
mustFail(@() READER_fit(X,Y,U,struct('search',2)));
mustFail(@() READER(X,X,Y,struct('maxIT',3)));
assert(all(ismember(reshape(READER_predict(signed,T),[],1),[-1 1])));
constant = READER_fit(X,zeros(1,32),[]);
assert(~any(READER_predict(constant,T)));
mustFail(@() READER_predict(m,T(:,1:8)));
mustFail(@() READER_fit(X,Y,U,struct('dim',0)));
mustFail(@() READER_fit(X,Y,U,struct('trial',1)));
mustFail(@() READER_fit(ones(size(X)),Y,U));
mustFail(@() READER_fit(X,Y+1,U));
mustFail(@() READER_fit(X,Y,U(:,1:4)));
o = struct('seed',4,'epsIt',0,'maxIt',6,'checkpoints',[1 3 6], ...
    'stopFcn',@(order,k) k==3 && numel(order)==9);
[id,st] = READER([X;U],X,Y,o);
assert(isequal(st.checkpoints,[1 3]) && st.iterations==3 && strcmp(st.status,'validation'));
assert(isequal(id,st.orders(:,2)));
o.stopFcn = @(order,k) 2;
mustFail(@() READER([X;U],X,Y,o));
fprintf('READER selection and evaluation tests passed.\n');
end

function mustFail(call)
try
    call();
catch
    return
end
error('test:MissingError','Expected invalid input to be rejected.');
end
