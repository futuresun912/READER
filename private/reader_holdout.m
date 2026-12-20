function [train,val,keep] = reader_holdout(X,U,seed)
%READER_HOLDOUT Split labeled groups and remove their copies from U.
[~,~,group] = unique(X,'rows');
n = max(group);
if n<2, error('READER:Split','Need at least two distinct labeled training rows.'); end
old = rng;
reset = onCleanup(@() rng(old)); %#ok<NASGU>
rng(seed,'twister');
order = randperm(n);
val = ismember(group,order(1:max(1,round(n/4))));
train = ~val;
% A copy of a validation example may also occur in the unlabeled pool.
keep = true(size(U,1),1);
if ~isempty(U), keep = ~ismember(U,X(val,:),'rows'); end
end
