function study = benchmark_features(file,folds,seed)
%BENCHMARK_FEATURES Compare one ranking across feature budgets.
%   study = benchmark_features('data/enron.mat') uses five grouped folds,
%   30% labeled training groups, and a fixed unweighted linear SVM.
%   The optional arguments select folds (default 1:5) and seed (9127).
%   Compare nested top 10%, 30% and 60% subsets against one paired
%   random order and all columns. No classifier calibration is used.
if nargin<2, folds = 1:5; end
if nargin<3, seed = 9127; end
[data,target,splits] = reader_folds(file,seed,folds,0.30);
root = fileparts(fileparts(mfilename('fullpath')));
before = rng;
savedPath = path;
restore = onCleanup(@() restoreSession(before,savedPath)); %#ok<NASGU>
addpath(fullfile(root,'func'),fullfile(root,'eval'));
d = size(data,2);
records = cell(1,numel(splits));
for i = 1:numel(splits)
    s = splits(i);
    X = data(s.labeled,:);
    U = data(s.unlabeled,:);
    Y = target(:,s.labeled);
    Xt = data(s.test,:);
    rng(s.seed,'twister');
    s.randomOrder = randperm(d)';
    start = tic;
    [s.order,s.config] = READER_select(X,Y,U,s.seed);
    s.rankSeconds = toc(start);
    s.budgets = [0.1 0.3 0.6];
    selected = cell(1,numel(s.budgets));
    random = cell(size(selected));
    for j = 1:numel(s.budgets)
        m = max(1,round(s.budgets(j)*d));
        selected{j} = fixedBR(X,Y,Xt,s.order(1:m));
        random{j} = fixedBR(X,Y,Xt,s.randomOrder(1:m));
    end
    s.all = fixedBR(X,Y,Xt,(1:d)');
    s.labels = target(:,s.test);
    s.all = evaluate(s.all,s.labels);
    s.selected = evaluate([selected{:}],s.labels);
    s.random = evaluate([random{:}],s.labels);
    for j = 1:numel(s.budgets)
        fprintf('Fold %d  %3d columns  Macro-F1 %.5f  Micro-F1 %.5f\n', ...
            s.fold,numel(s.selected(j).columns),s.selected(j).macroF1,s.selected(j).microF1);
    end
    records{i} = s;
end
study = [records{:}];
end

function r = fixedBR(X,Y,T,columns)
start = tic;
[P,S] = BR(X(:,columns),Y,T(:,columns));
r = struct('columns',columns,'predictions',P,'scores',S,'seconds',toc(start));
end

function records = evaluate(records,truth)
for i = 1:numel(records)
    f = Evaluation(records(i).predictions,truth);
    records(i).macroF1 = f(1);
    records(i).microF1 = f(2);
end
end

function restoreSession(before,savedPath)
rng(before);
path(savedPath);
end
