function test_stability()
%TEST_STABILITY Check ranking, inference, ties and held-out isolation.
state = rng;
reset = onCleanup(@() rng(state)); %#ok<NASGU>
rng(876);
data = randn(85,15);
target = double(data(:,1:5)>.4).';
X = data(1:47,:);
U = data(48:69,:);
Y = target(:,1:47);
before = rng;
prior = path;
[order,s] = READER_stable(X,Y,U,61);
assert(isequal(before,rng) && strcmp(prior,path));
assert(isequal(s.orders(:,1),READER_select(X,Y,U,61)));
assert(isequal(s.orders(:,2),READER_select(X,Y,U,61,1)));
assert(isequal(s.orders(:,3),READER_stable(X,Y,U,61,0)));
assert(isequal(order,s.orders(:,5)));
assert(isequal(sort(s.orders,1),repmat((1:15)',1,5)));
assert(isequal(order,READER_stable(sparse(X),sparse(2*Y-1),sparse(U),61)));
assert(isequal(READER_stable(X,Y),READER_stable(X,Y,[])));
assert(all(diff(s.spread(s.orders(:,4)))<=0));
assert(isequal(s.ranks(:,5),s.ranks(:,[1 2 4])*[.25;.25;.5]));
assert(all(diff(s.ranks(order,5))>=0));
[zero,z] = READER_stable(zeros(47,4),Y);
assert(isequal(zero,(1:4)') && all(z.ranks(:)==2.5));
X(:,2) = X(:,1);
[~,dup] = READER_stable(X,Y);
assert(dup.ranks(1,4)==dup.ranks(2,4));
assert(isequal(READER_stable(X(:,1),Y),1));
for bad = {[],NaN,-1,Inf,[.1 .3],.51,1i}
    failed = false;
    try
        READER_stable(X,Y,[],1,bad{1});
    catch
        failed = true;
    end
    assert(failed);
end
file = [tempname '.mat'];
drop = onCleanup(@() delete(file)); %#ok<NASGU>
save(file,'data','target','-v7');
b = benchmark_stability(file,3);
assert(isequal(before,rng) && strcmp(prior,path));
assert(isequal(b.columns,b.profile.orders(1:9,:)));
assert(isequal(size(b.metrics),[2 5]) && all(isfinite(b.metrics(:))));
% Changing the dispersion weight affects only the postprocessed order.
alt = benchmark_stability(file,3,83291,.30,.60,.2);
assert(b.profile.weight==.5 && alt.profile.weight==.2);
assert(isequal(b.predictions(:,:,1:4),alt.predictions(:,:,1:4)));
r = b.profile.ranks;
scores = .8*r(:,3)+.2*r(:,4);
[~,idx] = sortrows([scores,r(:,[3 1]),(1:size(r,1))']);
assert(isequal(alt.profile.orders(:,5),idx));
assert(isequal(alt.profile.ranks(:,5),scores));
target(:,b.test) = 1-target(:,b.test);
save(file,'data','target','-v7');
c = benchmark_stability(file,3);
assert(isequal(c.profile,b.profile) && isequal(c.predictions,b.predictions));
assert(isequal(c.truth,~b.truth));
disp('READER stability checks passed.');
end
