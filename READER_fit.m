function [model,report] = READER_fit(X,Y,U,opts)
%READER_FIT Select a linear binary relevance model on READER features.
%   [model,report] = READER_fit(X,Y,U,opts) takes labeled training rows X,
%   labels-by-samples Y and unlabeled training rows U (or []). Test rows
%   never enter this function. Use READER_predict(model,Xtest) to predict.
%
%   opts.dim          Retained fraction, rounded to nearest (default 0.6).
%   opts.numFeatures  Exact positive integer count, mutually exclusive with dim.
%   opts.seed         Seed for the grouped inner holdout (default 2017).
%   opts.ridgeScale   Positive relative ridge penalty (default 0.1). Use
%                     'auto' to compare 0.1 and 1 on inner validation.
%   opts.search       Compare four rankings with a fixed classifier (false).
%   opts.trials       Extra Optuna proposals (0). Positive values enable search.
%
%   By default READER_select determines one order for every budget.
%   Classifier calibration cannot change this order. With search or automatic scaling,
%   the ranking objective uses raw columns, unweighted SVMs and cutoff 0.
if nargin<4, opts = struct(); end
if nargin<3, U = []; end
opts = fitOptions(opts);
[X,Y,U,signed] = reader_training(X,Y,U);
Y = full(Y);
m = max(1,round(opts.dim*size(X,2)));
if isfield(opts,'numFeatures')
    validateattributes(opts.numFeatures,{'numeric'}, ...
        {'scalar','real','integer','positive','<=',size(X,2)},mfilename,'numFeatures');
    m = double(opts.numFeatures);
end
previousPath = path;
root = fileparts(mfilename('fullpath'));
restore = onCleanup(@() path(previousPath)); %#ok<NASGU>
addpath(fullfile(root,'func'),fullfile(root,'eval'));

[train,val,keep] = reader_holdout(X,U,opts.seed);
A = X(train,:);
B = X(val,:);
YA = Y(:,train);
YB = Y(:,val);
[ranks,best,selected,scores,history,steps] = ...
    reader_search(A,YA,U(keep,:),B,YB,m,opts);

% Freeze the feature subset before tuning preprocessing, costs and cutoffs.
[classifiers,winner] = chooseClassifier(A(:,selected),YA,B(:,selected),YB,scores);
chosen = classifiers(winner);
config = ranks(best).options;
order = READER([X;U],X,Y,config);
cols = order(1:m);
[Z,map] = reader_transform(X(:,cols),chosen.transform);
[~,~,~,classifier] = BR(Z,Y,zeros(0,m),chosen.svm);
classifier.signed = signed;
model = struct('width',size(X,2),'columns',cols,'transform',map, ...
    'classifier',classifier,'threshold',chosen.threshold,'atLeastOne',chosen.atLeastOne, ...
    'ranking',config,'svm',chosen.svm);
report = struct('training',find(train),'validation',find(val), ...
    'excludedUnlabeled',find(~keep),'order',order,'ranks',ranks, ...
    'classifiers',classifiers,'bestRank',best,'bestClassifier',winner, ...
    'seed',opts.seed,'history',history,'refitSteps',config.maxIt, ...
    'totalSteps',steps+config.maxIt,'svmFits',numel(ranks)+numel(classifiers));
end

function opts = fitOptions(opts)
defaults = struct('dim',0.6,'seed',2017,'ridgeScale',0.1,'trials',0,'search',false);
allowed = [fieldnames(defaults); {'numFeatures'}];
if ~isstruct(opts) || ~isscalar(opts) || ~isempty(setdiff(fieldnames(opts),allowed))
    error('READER:Options','READER_fit accepts dim, numFeatures, ridgeScale, seed, trials and search.');
end
if isfield(opts,'numFeatures') && isfield(opts,'dim')
    error('READER:Options','Supply either numFeatures or dim.');
end
for name = fieldnames(defaults)'
    key = name{1};
    if ~isfield(opts,key), opts.(key) = defaults.(key); end
end
validateattributes(opts.seed,{'numeric'},{'scalar','integer','real','>=',0,'<=',2^32-1});
validateattributes(opts.trials,{'numeric'},{'scalar','integer','real','>=',0,'<=',100});
validateattributes(opts.dim,{'numeric'},{'scalar','real','positive','<=',1});
if ~(islogical(opts.search) && isscalar(opts.search))
    validateattributes(opts.search,{'numeric'},{'scalar','real','integer','>=',0,'<=',1});
end
if isequal(opts.ridgeScale,'auto') || (isstring(opts.ridgeScale) && ...
        isscalar(opts.ridgeScale) && strcmp(opts.ridgeScale,'auto'))
    opts.ridgeScale = 'auto';
else
    validateattributes(opts.ridgeScale,{'numeric'},{'real','scalar','positive','finite'});
    opts.ridgeScale = full(double(opts.ridgeScale));
end
opts.seed = double(opts.seed);
opts.trials = double(opts.trials);
opts.dim = double(opts.dim);
opts.search = opts.search || opts.trials>0;
end

function [classifiers,winner] = chooseClassifier(A,YA,B,YB,firstScores)
m = size(A,2);
recipes = {'raw',1,0; 'raw',.01,0; 'unit',1,0; 'tfidf',1,.5; ...
    'unit',4,.5; 'standard',1/m,0; 'raw',.1,.75; 'raw',.01,.5};
winner = 1;
records = cell(1,size(recipes,1));
for j = 1:numel(records)
    param = struct('C',recipes{j,2},'classPower',recipes{j,3});
    if j==1
        score = firstScores;
    else
        [Z,map] = reader_transform(A,recipes{j,1});
        V = reader_transform(B,map);
        [~,score] = BR(Z,YA,V,param);
    end
    r = reader_calibrate(score,YB,YA);
    r.transform = recipes{j,1};
    r.svm = param;
    records{j} = r;
    if r.quality>records{winner}.quality, winner = j; end
end
classifiers = [records{:}];
end
