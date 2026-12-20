function study = benchmark_paper(file,folds,seed,rates)
%BENCHMARK_PAPER Compare fixed and calibrated classifiers at Table 2 budgets.
%   s = benchmark_paper('data/enron.mat') runs grouped five-fold evaluation
%   at 10%, 30% and 50% labeled training groups, retaining 60% of features.
%   Optional arguments select folds (1:5), seed (42527) and rates.
%   Each row of s is one rate and each column one fold. See docs/PAPER.md.
if nargin<1, file = fullfile(fileparts(fileparts(mfilename('fullpath'))),'data','enron.mat'); end
if nargin<2, folds = 1:5; end
if nargin<3, seed = 42527; end
if nargin<4, rates = [0.1 0.3 0.5]; end
validateattributes(rates,{'numeric'},{'vector','nonempty','real','positive','<=',1});
if numel(unique(rates))~=numel(rates)
    error('READER:Benchmark','Each labeled rate must be distinct.');
end
saved = path;
state = rng;
restore = onCleanup(@() restoreSession(saved,state)); %#ok<NASGU>
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'func'),fullfile(root,'eval'));
records = cell(numel(rates),numel(folds));
for j = 1:numel(rates)
    [data,labels,splits] = reader_folds(file,seed,folds,rates(j));
    for i = 1:numel(splits)
        s = splits(i);
        s.rate = rates(j);
        X = data(s.labeled,:);
        U = data(s.unlabeled,:);
        Y = labels(:,s.labeled);
        T = data(s.test,:);
        opts = struct('dim',.60,'seed',s.seed);
        [model,r] = READER_fit(X,Y,U,opts);
        s.columns = model.columns;
        s.innerTrain = s.labeled(r.training);
        s.validation = s.labeled(r.validation);
        s.recipe = r.bestClassifier;
        s.threshold = model.threshold;
        s.repair = model.atLeastOne;
        % Both predictors have identical inputs, ranking and label budget.
        Z = T(:,s.columns);
        s.fixed = logical(BR(X(:,s.columns),Y,Z)>0);
        s.calibrated = logical(READER_predict(model,Z,'selected')>0);
        s.truth = logical(labels(:,s.test)>0);
        s.metrics = [Evaluation(s.fixed,s.truth),Evaluation(s.calibrated,s.truth)];
        fprintf('Fold %d  labeled %.0f%%  fixed %.5f / %.5f  calibrated %.5f / %.5f\n', ...
            s.fold,100*s.rate,s.metrics(:));
        records{j,i} = s;
    end
end
study = reshape([records{:}],size(records));
end

function restoreSession(saved,state)
path(saved);
rng(state);
end
