function study = benchmark_claims(file,mode)
%BENCHMARK_CLAIMS Check the two solvers and trace the relaxed objective.
%   benchmark_claims() runs a quick check on the bundled Enron dataset.
%   study = benchmark_claims('data/enron.mat','full') runs five paired
%   folds and a separate optimization trace on all rows. See docs/CLAIMS.md.
%   Only the paired folds measure held-out predictive performance.
root = fileparts(fileparts(mfilename('fullpath')));
if nargin<1, file = fullfile(root,'data','enron.mat'); end
if nargin<2, mode = 'quick'; end
if isa(mode,'string') && isscalar(mode), mode = char(mode); end
if ~ischar(mode) || ~isrow(mode) || ~any(strcmp(mode,{'quick','full'}))
    error('READER:Benchmark','Choose quick or full.');
end
if strcmp(mode,'quick')
    folds = 1;
    steps = 1;
    traceSteps = 3;
else
    folds = 1:5;
    steps = 5;
    traceSteps = 100;
end
seed = 32729;
before = rng;
saved = path;
cleanup = onCleanup(@() restoreSession(before,saved)); %#ok<NASGU>
addpath(fullfile(root,'func'),fullfile(root,'eval'));
[X,Y,splits] = reader_folds(file,seed,folds,0.30);
opts = struct('alpha',1,'beta',1,'gamma',1,'p',5,'sigma',1, ...
    'k',0.3,'maxIt',steps,'epsIt',0,'seed',seed);
m = max(1,round(0.3*size(X,2)));
solvers = {@READERalg1,@READER};
pairs = cell(1,numel(splits));
for i = 1:numel(splits)
    s = splits(i);
    train = sort([s.labeled;s.unlabeled]);
    Xw = X(train,:);
    Xl = X(s.labeled,:);
    Yl = Y(:,s.labeled);
    opts.seed = s.seed;
    order = [1 2];
    if mod(s.fold,2)==0, order = [2 1]; end
    records = cell(1,2);
    for j = order
        solve = solvers{j};
        start = cputime;
        [ranked,stats] = solve(Xw,Xl,Yl,opts);
        seconds = cputime-start;
        cols = ranked(1:m);
        pred = BR(Xl(:,cols),Yl,X(s.test,cols));
        records{j} = struct('columns',cols,'objective',stats.objective, ...
            'cpuSeconds',seconds,'predictions',pred);
        if j==1
            s.normalization = stats.normalization;
        end
    end
    for j = 1:2
        records{j}.f1 = Evaluation(records{j}.predictions,Y(:,s.test));
    end
    s.algorithms = [records{:}];
    fprintf('Fold %d  Algorithm 1 %.4g s  Algorithm 2 %.4g s  joint residual %.3g\n', ...
        s.fold,records{1}.cpuSeconds,records{2}.cpuSeconds,s.normalization.joint);
    pairs{i} = s;
end
study = struct('folds',[pairs{:}],'seed',seed,'steps',steps);

% Separate Figure 5 diagnostic. No test score or model selection uses it.
[~,~,group] = unique(X,'rows');
rng(seed,'twister');
labeled = ismember(group,randperm(max(group),round(max(group)/2)));
opts.seed = seed;
opts.maxIt = traceSteps;
[~,stats] = READER(X,X(labeled,:),Y(:,labeled),opts);
values = stats.objective;
relative = abs(diff(values))./max(eps,abs(values(1:end-1)));
step = find(relative<1e-5,1);
if isempty(step), step = NaN; else, step = step+1; end
study.trace = struct('labeled',find(labeled),'options',opts,'objective',values, ...
    'relativeChange',relative,'firstSmallChange',step,'relaxedGap',stats.relaxedGap);
fprintf('Relaxed objective %.6g to %.6g in %d updates. ',values(1),values(end),numel(values));
if isnan(step)
    fprintf('No relative change below 1e-5.\n');
else
    fprintf('First relative change below 1e-5 at %d.\n',step);
end
end

function restoreSession(before,saved)
rng(before);
path(saved);
end
