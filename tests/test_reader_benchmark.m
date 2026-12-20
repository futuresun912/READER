function test_reader_benchmark()
%TEST_READER_BENCHMARK Verify paired budgets, label encodings and isolation.
file = [tempname '.mat'];
cleanup = onCleanup(@() delete(file)); %#ok<NASGU>
rng(39,'twister');
data = rand(95,20);
data(94:95,:) = data(1:2,:);
target = double(data(:,1:6)>.7)';
save(file,'data','target','-v7');
before = rng;
savedPath = path;
study = benchmark_features(file,[3 1],91);
assert(isequal([study.fold],[3 1]));
assert(isequal(before,rng) && strcmp(savedPath,path));
s = study(1);
assert(isempty(intersect(data(s.test,:),data([s.labeled;s.unlabeled],:),'rows')));
assert(isempty(intersect(data(s.labeled,:),data(s.unlabeled,:),'rows')));
for k = 1:3
    m = round(s.budgets(k)*size(data,2));
    assert(isequal(s.selected(k).columns,s.order(1:m)));
    assert(isequal(s.random(k).columns,s.randomOrder(1:m)));
end
opts = struct('seed',91,'fold',3);
r = benchmark_reader(file,opts);
assert(isequal(r.test,s.test) && isequal(r.labeled,s.labeled));
assert(isequal(s.order,r.report.order,r.methods(3).ranked));
assert(isequal(s.selected(3).predictions,r.methods(3).predictions));
target = 2*target-1;
save(file,'data','target','-v7');
t = benchmark_reader(file,opts);
for j = 1:numel(r.methods)
    assert(isequal(t.methods(j).ranked,r.methods(j).ranked));
    assert(isequal(t.methods(j).predictions,r.methods(j).predictions));
end
% Changing only held-out targets must leave all predictions unchanged.
target(:,r.test) = -target(:,r.test);
save(file,'data','target','-v7');
u = benchmark_reader(file,opts);
assert(isequal(u.report,r.report));
for j = 1:numel(r.methods)
    assert(isequal(u.methods(j).scores,r.methods(j).scores));
end
assert(isequal(before,rng) && strcmp(savedPath,path));
fprintf('READER feature benchmark tests passed.\n');
end
