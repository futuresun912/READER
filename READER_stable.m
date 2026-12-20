function [order,info] = READER_stable(X,Y,U,seed,weight)
%READER_STABLE Combine two READER orders with a training dispersion rank.
%   order = READER_stable(X,Y,U) uses exactly the READER_select preset,
%   once with each ridge scale 0.1 and 1, sharing both graphs. It averages
%   the two row-norm ranks, then gives this average and the rank by input
%   standard deviation equal weight. Keep order(1:m) for budget m.
%
%   The optional fourth argument sets the fallback seed. The fifth sets
%   the weight of input dispersion between 0 and 0.5 (default 0.5). Pass
%   zero to combine only supervised row-norm rankings. X and U must contain
%   training samples only. Y has labels in rows. Supply [] if U is empty.
%   Use comparable feature units. A large spread can also reflect noise.
%   This optional postprocessing leaves the READER objective unchanged.
%
%   info.orders has columns for scale 0.1, scale 1, consensus without
%   dispersion, dispersion alone and the returned ordering, respectively.
%   info.ranks is the corresponding score matrix before tie breaking.
%   Lower scores rank first. Equal component values use average ranks.
scope = setup_READER('core'); %#ok<NASGU>
if nargin<3, U = []; end
if nargin<4, seed = 2017; end
if nargin<5, weight = 0.5; end
validateattributes(seed,{'numeric'},{'real','scalar','integer','>=',0,'<=',2^32-1});
validateattributes(weight,{'numeric'},{'real','scalar','>=',0,'<=',0.5});
weight = full(double(weight));
[X,Y,U] = reader_training(X,Y,U);
[pool,X,Y,o] = reader_options([X;U],X,Y,reader_preset(double(seed)));
solve = reader_prepare(pool,X,Y,o);
d = size(X,2);
orders = zeros(d,5);
ranks = zeros(d,5);
scales = [0.1 1];
for i = 1:2
    o.ridgeScale = scales(i);
    [orders(:,i),stats] = solve(o);
    ranks(:,i) = midranks(stats.scores,orders(:,i));
    clear stats
end
clear solve
ranks(:,3) = mean(ranks(:,1:2),2);
spread = full(std(pool,1,1)).';
if any(~isfinite(spread))
    error('READER:Numerics','Rescale the inputs to obtain finite column spreads.');
end
[~,orders(:,4)] = sort(spread,'descend');
ranks(:,4) = midranks(spread,orders(:,4));
ranks(:,5) = (1-weight)*ranks(:,3)+weight*ranks(:,4);
% Prefer the original profile on ties, then the lower column index.
[~,orders(:,3)] = sortrows([ranks(:,[3 1]),(1:d)']);
[~,order] = sortrows([ranks(:,[5 3 1]),(1:d)']);
if nargout>1
    orders(:,5) = order;
    info = struct('orders',orders,'ranks',ranks,'weight',weight, ...
        'scales',scales,'spread',spread);
end
end

function r = midranks(values,idx)
% Average the positions of all features with exactly tied scores.
run = [true; diff(values(idx))~=0];
starts = find(run);
centers = (starts+[starts(2:end)-1; numel(idx)])/2;
r = zeros(numel(idx),1);
r(idx) = centers(cumsum(run));
end
