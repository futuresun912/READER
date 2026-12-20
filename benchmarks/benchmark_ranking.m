function study = benchmark_ranking(file,folds,seed,rate,budget,withAuto)
%BENCHMARK_RANKING Isolate the ridge start at a fixed feature budget.
%   study = benchmark_ranking('data/enron.mat') uses seed 61937, five
%   grouped folds, 30% labeled training groups and 60% of input columns.
%   Each fold stores the two complete READER rankings and the predictions
%   for five subsets. Columns 1 and 2 of .metrics are ridgeScale 0.1 and 1.
%   Columns 3:5 are independent seeded permutations. Rows are Macro-F1 and
%   Micro-F1. Every arm uses unweighted linear binary relevance at cutoff 0.
%   Set withAuto=true to also record the training-only choice, its inner
%   F1 values and the chosen column of .metrics in .autoIndex.
if nargin<1, file = fullfile(fileparts(fileparts(mfilename('fullpath'))),'data','enron.mat'); end
if nargin<2, folds = 1:5; end
if nargin<3, seed = 61937; end
if nargin<4, rate = .30; end
if nargin<5, budget = .60; end
if nargin<6, withAuto = false; end
if ~(islogical(withAuto) && isscalar(withAuto))
    validateattributes(withAuto,{'numeric'},{'scalar','real','integer','>=',0,'<=',1});
end
validateattributes(budget,{'numeric'},{'scalar','real','positive','<=',1});
validateattributes(seed,{'numeric'},{'scalar','real','integer','>=',0,'<=',2^32-2006});
saved = path;
state = rng;
restore = onCleanup(@() restoreSession(saved,state)); %#ok<NASGU>
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'func'),fullfile(root,'eval'));
[data,labels,splits] = reader_folds(file,seed,folds,rate);
d = size(data,2);
m = max(1,round(double(budget)*d));
records = cell(1,numel(splits));
for j = 1:numel(splits)
    s = splits(j);
    X = data(s.labeled,:);
    Y = labels(:,s.labeled);
    U = data(s.unlabeled,:);
    if withAuto
        cfg = struct('seed',s.seed,'ridgeScale','auto','trials',0,'search',false);
        [a,b,keep] = reader_holdout(X,U,s.seed);
        [ranks,s.autoIndex] = reader_search(X(a,:),Y(:,a),U(keep,:),X(b,:),Y(:,b),m,cfg);
        s.innerF1 = [ranks.f1];
        s.validation = s.labeled(b);
    end
    [pool,X,Y,opts] = reader_options([X;U],X,Y,reader_preset(s.seed));
    % The two solvers use exactly the same feature and label graphs.
    solve = reader_prepare(pool,X,Y,opts);
    s.scales = [.1 1];
    s.order = zeros(d,2);
    for i = 1:2
        opts.ridgeScale = s.scales(i);
        s.order(:,i) = solve(opts);
    end
    clear solve pool
    s.columns = zeros(m,5);
    s.columns(:,1:2) = s.order(1:m,:);
    for i = 1:3
        rng(s.seed+1000*(i-1),'twister');
        perm = randperm(d);
        s.columns(:,i+2) = perm(1:m).';
    end
    s.predictions = false(size(Y,1),numel(s.test),5);
    for i = 1:5
        cols = s.columns(:,i);
        s.predictions(:,:,i) = BR(X(:,cols),Y,data(s.test,cols))>0;
    end
    s.truth = labels(:,s.test)>0;
    s.metrics = zeros(2,5);
    for i = 1:5
        s.metrics(:,i) = Evaluation(s.predictions(:,:,i),s.truth);
    end
    records{j} = s;
end
study = [records{:}];
end

function restoreSession(saved,state)
path(saved);
rng(state);
end
