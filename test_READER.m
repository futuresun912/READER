function test_READER(withOptuna)
%TEST_READER Run the portable test suite. Pass true to also check Optuna.
if nargin<1, withOptuna = false; end
root = fileparts(mfilename('fullpath'));
saved = path;
state = rng;
resetPath = onCleanup(@() path(saved)); %#ok<NASGU>
resetRng = onCleanup(@() rng(state)); %#ok<NASGU>
addpath(fullfile(root,'func'),fullfile(root,'eval'),fullfile(root,'tests'));
test_reader_graph;
test_reader_solver;
test_reader_alg1;
test_BR;
test_reader_fit(withOptuna);
test_reader_benchmark;
testCalibration;
testClaims;
fprintf('READER tests passed.\n');
end

function testClaims()
% The feature budget applies before every prediction transform.
rng(613,'twister');
data = rand(80,11);
target = double(data(:,1:6)>.6)';
X = data(1:40,:);
Y = target(:,1:40);
U = data(41:60,:);
T = data(61:end,:);
for budget = [1 4 size(X,2)]
    [model,r] = READER_fit(X,Y,U,struct('numFeatures',budget));
    cols = model.columns;
    assert(isequal(cols,r.order(1:budget)));
    assert(size(model.classifier.weights,1)==budget);
    [p,s] = READER_predict(model,T);
    [q,t] = READER_predict(model,T(:,cols),'selected');
    assert(isequal(p,q) && isequal(s,t));
    if budget<size(X,2)
        changed = T;
        changed(:,setdiff(1:size(X,2),cols)) = -100;
        [q,t] = READER_predict(model,changed);
        assert(isequal(p,q) && isequal(s,t));
    end
end
for count = {0,1.5,12,[]}
    expectError(@() READER_fit(X,Y,U,struct('numFeatures',count{1})));
end
expectError(@() READER_fit(X,Y,U,struct('dim',.5,'numFeatures',5)));
expectError(@() READER_predict(model,T(:,2:end),'selected'));
expectError(@() READER_predict(model,T,'guess'));

% The relaxed problem admits a completely uninformative zero solution.
o = struct('k',.5,'maxIt',2,'W0',zeros(size(X,2),3));
[~,zero] = READER([X;U],X,Y,o);
assert(zero.relaxedGap==0 && ~any(zero.W(:)) && ~any(zero.V(:)));
[~,fixed] = READER([X;U],X,Y,struct('gamma',0,'maxIt',1));
assert(isempty(fixed.relaxedGap) && isequal(fixed.V,Y'));

file = [tempname '.mat'];
cleanup = onCleanup(@() delete(file)); %#ok<NASGU>
save(file,'data','target','-v7');
before = rng;
saved = path;
study = benchmark_claims(file);
assert(isequal(before,rng) && strcmp(saved,path));
assert(study.steps==1 && numel(study.folds)==1);
residual = study.folds.normalization;
assert(residual.joint<1e-8 && residual.features+residual.labels>=1-1e-8);
assert(numel(study.trace.objective)==3 && study.trace.relaxedGap==study.trace.objective(end));
assert(all(diff(study.trace.objective)<=1e-9));
assert(all(arrayfun(@(r) numel(r.columns)==3,study.folds.algorithms)));
ablation = benchmark_ablation(file,1);
assert(isequal(before,rng) && strcmp(saved,path));
assert(isequal(size(ablation.metrics),[2 8]) && all(isfinite(ablation.metrics(:))));
assert(isequal(size(ablation.columns),[3 8]) && strcmp(ablation.names{1},'full'));
ranked = READER_select(data(ablation.labeled,:),target(:,ablation.labeled), ...
    data(ablation.unlabeled,:),ablation.seed);
assert(isequal(ablation.columns(:,1),ranked(1:3)));
assert(numel(ablation.permuted)==round(.2*numel(ablation.labeled)));
testPaper(file,data,target);
disp('READER feature budgets and solver diagnostics passed.');
end

function testPaper(file,data,target)
before = rng;
saved = path;
study = benchmark_paper(file,[2 4],42527,[.3 .5]);
assert(isequal(before,rng) && strcmp(saved,path));
assert(isequal(size(study),[2 2]));
for j = 1:size(study,2)
    a = study(1,j);
    b = study(2,j);
    assert(isequal(a.test,b.test) && all(ismember(a.labeled,b.labeled)));
end
for k = 1:numel(study)
    s = study(k);
    assert(isequal(sort([s.innerTrain;s.validation]),s.labeled));
    assert(isequal(sort([s.labeled;s.unlabeled;s.test]),(1:size(data,1))'));
    assert(numel(s.columns)==round(.60*size(data,2)));
    assert(isequal(s.truth,target(:,s.test)>0));
    fixed = BR(data(s.labeled,s.columns),target(:,s.labeled),data(s.test,s.columns));
    assert(isequal(fixed>0,s.fixed));
    assert(isequal(s.metrics,[Evaluation(s.fixed,s.truth),Evaluation(s.calibrated,s.truth)]));
end
expectError(@() benchmark_paper(file,1,42527,[.1 .1]));
end

function expectError(call)
try
    call();
catch
    return
end
error('test:MissingError','Expected invalid arguments to be rejected.');
end

function testCalibration()
% Two frequency bands require different thresholds on this fixture.
train = zeros(6,100);
train(1:3,1:4) = 1;
train(4:6,1:50) = 1;
truth = zeros(6,10);
truth(:,1:5) = 1;
scores = [.2*truth(1:3,:)-.75; .2*truth(4:6,:)-.1];
r = reader_calibrate(scores,truth,train);
assert(r.quality==1 && numel(r.threshold)==6);
pred = reader_decide(scores,r.threshold,r.atLeastOne,any(train>0,2));
assert(isequal(pred,truth));
end
