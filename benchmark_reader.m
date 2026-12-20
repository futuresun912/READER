function results = benchmark_reader(file,opts)
%BENCHMARK_READER Grouped five-fold comparison on a multi-label MAT file.
%   results = benchmark_reader('data/enron.mat') runs all current methods.
%   The MAT file contains data (samples by features) and target (labels
%   by samples). Identical feature rows stay together in each partition.
%   The default uses 30% of training groups for labels and 60% of features.
%
%   Options include rate, dim, seed (2017), fold (1:5) and trials (0).
%   Set mode to 'baseline' to skip READER_fit and its classifier control.
%   Set originalFolder to a separate trusted checkout of d678c9b to include
%   the original ranking with the same native BR classifier as the controls.
%   A fold saves row indices, labels and one methods record per comparison.
%   Columns and indices are 1-based. Macro and micro F1 are fractions.
%   The 'ridge' control uses k = 0.5 and two updates. 'selected_br' and
%   'tuned' share the selected features. Only 'tuned' uses the fitted
%   decision rule. Fit times for the rank controls exclude BR training.
if nargin<2, opts = struct(); end
if ~isstruct(opts) || ~isscalar(opts)
    error('READER:Benchmark','Supply a scalar options structure.');
end
defaults = struct('rate',0.3,'dim',0.6,'seed',2017,'fold',1:5, ...
    'mode','all','trials',0,'originalFolder','');
keys = fieldnames(defaults);
for i = 1:numel(keys)
    key = keys{i};
    if ~isfield(opts,key), opts.(key) = defaults.(key); end
end
validateattributes(opts.seed,{'numeric'},{'scalar','real','integer','>=',0,'<=',2^32-6});
validateattributes(opts.fold,{'numeric'},{'vector','nonempty','real','integer','>=',1,'<=',5});
validateattributes(opts.trials,{'numeric'},{'scalar','real','finite','integer','nonnegative'});
for key = {'rate','dim'}
    validateattributes(opts.(key{1}),{'numeric'},{'scalar','real','positive','<=',1});
end
if isa(opts.mode,'string') && isscalar(opts.mode), opts.mode = char(opts.mode); end
if isa(opts.originalFolder,'string') && isscalar(opts.originalFolder)
    opts.originalFolder = char(opts.originalFolder);
end
if numel(unique(opts.fold))~=numel(opts.fold) || ~ischar(opts.mode) || ...
        ~any(strcmp(opts.mode,{'all','baseline'}))
    error('READER:Benchmark','Use distinct folds and mode all or baseline.');
end
cwd = pwd;
savedPath = path;
savedRng = rng;
cleanup = onCleanup(@() restoreSession(cwd,savedPath,savedRng)); %#ok<NASGU>
root = fileparts(mfilename('fullpath'));
a = load(file,'data','target');
data = double(a.data);
target = double(a.target);
if size(data,1)~=size(target,2)
    error('READER:Benchmark','Use samples in data rows and target columns.');
end
original = '';
if ~isempty(opts.originalFolder)
    cd(opts.originalFolder);
    original = pwd;
    assert(~strcmp(original,root),'Supply a separate original checkout.');
    addpath(fullfile(original,'func','dr'));
end
cd(root);
addpath(fullfile(root,'func'),fullfile(root,'eval'));
[~,~,group] = unique(data,'rows');
ng = max(group);
assert(~isempty(ng) && ng>=5,'At least five distinct feature rows are required.');
rng(double(opts.seed),'twister');
part = zeros(ng,1);
part(randperm(ng)) = mod(0:ng-1,5)+1;
m = max(1,round(double(opts.dim)*size(data,2)));
folds = double(opts.fold(:).');
records = cell(1,numel(folds));
for i = 1:numel(folds)
    fold = folds(i);
    seed = double(opts.seed)+fold;
    rng(seed,'twister');
    trainGroups = find(part~=fold);
    order = trainGroups(randperm(numel(trainGroups)));
    n = max(1,round(double(opts.rate)*numel(order)));
    labeled = find(ismember(group,order(1:n)));
    unlabeled = find(ismember(group,order(n+1:end)));
    test = find(part(group)==fold);
    X = data(labeled,:);
    U = data(unlabeled,:);
    Xw = [X;U];
    Y = target(:,labeled);
    Xt = data(test,:);
    o = struct('seed',seed,'alpha',1,'beta',0.1,'gamma',10,'p',5, ...
        'k',0.1,'maxIt',100,'epsIt',1e-3);
    if ~isempty(original)
        cd(original);
        clear READER constructW EuDist2 NormalizeFea
        assert(strcmp(which('READER'),fullfile(original,'READER.m')));
        assert(strcmp(which('constructW'),fullfile(original,'func','dr','constructW.m')));
        rng(seed,'twister');
        clock = tic;
        ranked = READER(Xw,X,Y,o);
        rankingTime = toc(clock);
        cd(root);
        clear READER
        legacy = control('original',ranked,m,X,Y,Xt,rankingTime,NaN);
    end
    assert(strcmp(which('READER'),fullfile(root,'READER.m')));
    clock = tic;
    [ranked,s] = READER(Xw,X,Y,o);
    methods = control('current',ranked,m,X,Y,Xt,toc(clock),s.iterations);
    if ~isempty(original), methods = [legacy methods]; end
    o.init = 'ridge';
    o.k = 0.5;
    o.maxIt = 2;
    clock = tic;
    [ranked,s] = READER(Xw,X,Y,o);
    methods(end+1) = control('ridge',ranked,m,X,Y,Xt,toc(clock),s.iterations);
    report = [];
    decision = [];
    if strcmp(opts.mode,'all')
        fitOpts = struct('seed',seed,'trials',opts.trials,'dim',opts.dim);
        clock = tic;
        [model,report] = READER_fit(X,Y,U,fitOpts);
        fitTime = toc(clock);
        columns = model.columns(:);
        assert(numel(columns)==m,'Selected feature count differs from the controls.');
        methods(end+1) = control('selected_br',columns,m,X,Y,Xt,NaN,NaN);
        clock = tic;
        [P,S] = READER_predict(model,Xt);
        methods(end+1) = record('tuned',columns,columns,P,S,fitTime,toc(clock),NaN);
        decision = struct('threshold',model.threshold,'atLeastOne',model.atLeastOne, ...
            'seenPositive',model.classifier.seenPositive);
    end
    % Freeze every prediction before accessing the held-out targets.
    labels = target(:,test);
    for j = 1:numel(methods)
        metrics = Evaluation(methods(j).predictions,labels);
        methods(j).macroF1 = metrics(1);
        methods(j).microF1 = metrics(2);
        fprintf('Fold %d  %-12s  MacroF1 %.6f  MicroF1 %.6f\n', ...
            fold,methods(j).name,metrics(1),metrics(2));
    end
    records{i} = struct('fold',fold,'seed',seed,'rate',opts.rate,'dim',opts.dim, ...
        'labeled',labeled,'unlabeled',unlabeled,'test',test,'labels',labels, ...
        'methods',methods,'report',report,'decision',decision);
end
results = [records{:}];
end

function item = control(name,ranked,m,X,Y,Xt,fitTime,iterations)
columns = ranked(1:m);
clock = tic;
[P,S] = BR(X(:,columns),Y,Xt(:,columns));
item = record(name,ranked,columns,P,S,fitTime,toc(clock),iterations);
end

function item = record(name,ranked,columns,P,S,fitTime,predictTime,iterations)
item = struct('name',name,'ranked',ranked(:),'columns',columns(:), ...
    'predictions',P,'scores',S,'fitTime',fitTime,'predictTime',predictTime, ...
    'iterations',iterations,'macroF1',NaN,'microF1',NaN);
end

function restoreSession(cwd,savedPath,savedRng)
cd(cwd);
path(savedPath);
rng(savedRng);
clear READER constructW EuDist2 NormalizeFea
end
