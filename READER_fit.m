function [model,report] = READER_fit(X,Y,U,opts)
%READER_FIT Select a READER ranking and linear binary relevance model.
%   [model,report] = READER_fit(X,Y,U,opts) takes labeled training rows X,
%   labels-by-samples Y, and separate unlabeled training rows U (or []).
%   Test data never enter this function. A grouped split within the labeled
%   budget selects a configuration. The selected model is then refitted.
%   opts.dim is the retained feature fraction (.6), opts.seed defaults to
%   2017 and opts.trials adds optional Optuna proposals (0 by default).
%   Use READER_predict(model,Xtest) for inference. See BENCHMARKS.md.
if nargin<4, opts = struct(); end
if nargin<3 || isempty(U), U = zeros(0,size(X,2)); end
if ~isstruct(opts) || ~isscalar(opts)
    error('READER:Options','Expected a scalar options structure.');
end
if ~isempty(setdiff(fieldnames(opts),{'dim','trials','seed'}))
    error('READER:Options','READER_fit accepts only dim, trials and seed.');
end
if ~isfield(opts,'dim'), opts.dim = 0.6; end
if ~isfield(opts,'seed'), opts.seed = 2017; end
if ~isfield(opts,'trials'), opts.trials = 0; end
validateattributes(opts.seed,{'numeric'},{'scalar','integer','real','>=',0,'<=',2^32-1});
validateattributes(opts.trials,{'numeric'},{'scalar','integer','real','>=',0,'<=',100});
validateattributes(opts.dim,{'numeric'},{'scalar','real','positive','<=',1});
seed = double(opts.seed);
if size(U,2)~=size(X,2) || ~(isnumeric(U)||islogical(U)) || ~ismatrix(U)
    error('READER:Features','Supply numeric unlabeled rows of matching width.');
end
[~,X,Y] = reader_options(X,X,Y);
U = double(U);
signed = any(Y(:)==-1);
if any(Y(:)~=1 & Y(:)~=-double(signed))
    error('READER:Labels','Labels must use 0/1 or -1/+1.');
end
Y = full(double(Y>0));
m = max(1,round(double(opts.dim)*size(X,2)));
previousPath = path;
root = fileparts(mfilename('fullpath'));
restore = onCleanup(@() path(previousPath)); %#ok<NASGU>
addpath(fullfile(root,'func'),fullfile(root,'eval'));
[train,val] = partition(X,seed);
A = X(train,:);
B = X(val,:);
YA = Y(:,train);
YB = Y(:,val);
% Compare complete ranking configurations at the same feature count.
% The small fixed list is always available without Python.
grid = [1 .1 10 .1 1 8; 1 .1 10 .5 2 2; 1 .1 10 .5 2 8; 1 .1 10 .5 3 2];
count = size(grid,1);
history = zeros(1,double(opts.trials));
[pool,A,YA,defaults] = reader_options([A;U],A,YA);
solve = reader_prepare(pool,A,YA,defaults);
clear pool
numRanks = count+double(opts.trials);
rankingSteps = 0;
best = 0;
for i = 1:numRanks
    if i<=count
        row = grid(i,:);
    else
        row = propose(seed,history(1:i-count-1));
    end
    config = rankingOptions(row,seed);
    if i==3
        order = ridgeOrder;
    else
        solver = defaults;
        for name = fieldnames(config)'
            key = name{1};
            solver.(key) = config.(key);
        end
        solver.rank = max(1,round(solver.k*size(YA,1)));
        if i==2
            % The short and long ridge budgets share all initial steps.
            solver.maxIt = grid(3,6);
            solver.checkpoints = grid(2,6);
            [ridgeOrder,snapshot] = solve(solver);
            order = snapshot.orders(:,1);
        else
            order = solve(solver);
        end
        rankingSteps = rankingSteps + solver.maxIt;
    end
    cols = order(1:m);
    [~,score] = BR(A(:,cols),YA,B(:,cols));
    r = calibrate(score,YB,YA);
    r.options = config;
    if i==1, ranks = repmat(r,1,numRanks); end
    ranks(i) = r;
    if i>count, history(i-count) = r.quality; end
    if best==0 || r.quality>ranks(best).quality
        best = i;
        selected = cols;
    end
end

clear solve snapshot
% Hold the ranking fixed while comparing only downstream SVM choices.
recipes = {'raw',1,0; 'raw',.01,0; 'unit',1,0; 'tfidf',1,.5; ...
    'unit',4,.5; 'standard',1/m,0; 'raw',.1,.75};
winner = 1;
for j = 1:size(recipes,1)
    param = struct('C',recipes{j,2},'classPower',recipes{j,3});
    if j==1
        r = rmfield(ranks(best),'options');
    else
        [Z,map] = reader_transform(A(:,selected),recipes{j,1});
        V = reader_transform(B(:,selected),map);
        [~,score] = BR(Z,YA,V,param);
        r = calibrate(score,YB,YA);
    end
    r.transform = recipes{j,1};
    r.svm = param;
    if j==1, classifiers = repmat(r,1,size(recipes,1)); end
    classifiers(j) = r;
    if r.quality>classifiers(winner).quality, winner = j; end
end
chosen = classifiers(winner);
config = ranks(best).options;
[order,info] = READER([X;U],X,Y,config);
cols = order(1:m);
[Z,map] = reader_transform(X(:,cols),chosen.transform);
[~,~,~,classifier] = BR(Z,Y,zeros(0,m),chosen.svm);
classifier.signed = signed;
model = struct('width',size(X,2),'columns',cols,'transform',map, ...
    'classifier',classifier,'threshold',chosen.threshold,'atLeastOne',chosen.atLeastOne, ...
    'ranking',config,'svm',chosen.svm);
report = struct('training',find(train),'validation',find(val),'ranks',ranks, ...
    'classifiers',classifiers,'bestRank',best,'bestClassifier',winner, ...
    'seed',seed,'history',history,'refitSteps',info.iterations, ...
    'totalSteps',rankingSteps+info.iterations, ...
    'svmFits',numel(ranks)+size(recipes,1));
end

function [train,val] = partition(X,seed)
% Keep identical labeled inputs together, even if the labels disagree.
[~,~,group] = unique(X,'rows');
n = max(group);
if n<2, error('READER:Split','Need at least two distinct labeled training rows.'); end
old = rng;
reset = onCleanup(@() rng(old)); %#ok<NASGU>
rng(seed,'twister');
order = randperm(n);
val = ismember(group,order(1:max(1,round(n/4))));
train = ~val;
end

function config = rankingOptions(row,seed)
starts = {'random','ridge','lasso'};
config = struct('alpha',row(1),'beta',row(2),'gamma',row(3), ...
    'k',row(4),'init',starts{row(5)},'maxIt',row(6),'epsIt',0,'seed',seed);
end

function result = calibrate(scores,truth,train)
cuts = [0 -.1 -.2 -.3 -.4 -.5 -.6 -.7 -.8 .1 .2];
seen = any(train>0,2);
best = -Inf;
for repair = [false true]
    for cut = cuts
        P = reader_decide(scores,cut,repair,seen);
        f = Evaluation(P,truth);
        if mean(f)>best
            best = mean(f);
            result = struct('quality',best,'f1',f,'threshold',cut,'atLeastOne',repair);
        end
    end
end
end

function row = propose(seed,scores)
script = fullfile(fileparts(mfilename('fullpath')),'reader_suggest.py');
if ispc
    command = ['python "' script '" '];
else
    q = char(39);
    script = strrep(script,q,[q '"' q '"' q]);
    command = ['python3 ' q script q ' '];
end
[status,output] = system([command sprintf('%d',seed) sprintf(' %.17g',scores)]);
row = sscanf(output,'%f').';
if status~=0 || numel(row)~=6 || ~all(isfinite(row)) || ...
        ~ismember(row(5),1:3) || ~ismember(row(6),1:3)
    error('READER:Optuna','Check the Python interpreter and Optuna installation. See BENCHMARKS.md.');
end
budget = [2 4 8];
row(6) = budget(row(6));
end
