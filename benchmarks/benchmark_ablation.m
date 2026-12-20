function study = benchmark_ablation(file,folds,seed)
%BENCHMARK_ABLATION Isolate graph, loss and initialization effects.
%   benchmark_ablation() checks one fold on the bundled Enron data.
%   study = benchmark_ablation('data/enron.mat',1:5,30817) uses 30%
%   labeled groups and 30% of the original columns. Each metrics matrix
%   has Macro-F1 and Micro-F1 in rows and the methods in names in columns.
%   The noise arms rotate 20% of training label sets for ranking only.
%   Every BR fit uses exactly the same unmodified training labels.
root = fileparts(fileparts(mfilename('fullpath')));
if nargin<1, file = fullfile(root,'data','enron.mat'); end
if nargin<2, folds = 1; end
if nargin<3, seed = 30817; end
[data,target,splits] = reader_folds(file,seed,folds,0.30);
before = rng;
savedPath = path;
restore = onCleanup(@() restoreSession(before,savedPath)); %#ok<NASGU>
addpath(fullfile(root,'func'),fullfile(root,'eval'));
m = max(1,round(0.30*size(data,2)));
records = cell(1,numel(splits));
for i = 1:numel(splits)
    s = splits(i);
    X = data(s.labeled,:);
    U = data(s.unlabeled,:);
    Y = full(target(:,s.labeled));
    Xw = [X;U];
    % Continue the fold's random sequence after its group permutation.
    rng(s.seed,'twister');
    randperm(size(unique(Xw,'rows'),1));
    idx = randperm(size(X,1),round(0.20*size(X,1)));
    noisy = Y;
    if numel(idx)>1
        noisy(:,idx) = Y(:,idx([2:end 1]));
    end
    s.changed = nnz(any(noisy~=Y,1));
    s.permuted = idx;
    [base,o] = READER_select(X,Y,U,s.seed);
    noU = READER_select(X,Y,[],s.seed);
    opts = o;
    opts.beta = 0;
    noX = READER(Xw,X,Y,opts);
    opts = o;
    opts.gamma = 0;
    opts.init = 'random';
    noY = READER(Xw,X,Y,opts);
    damaged = READER_select(X,noisy,U,s.seed);
    [sq,ridge] = controls(Xw,X,Y,o);
    sqNoise = controls(Xw,X,noisy,o);
    s.names = {'full','noU','beta0','gamma0','squared','noise_full', ...
        'noise_squared','ridge_only'};
    order = [base noU noX noY sq damaged sqNoise ridge];
    s.columns = order(1:m,:);
    s.metrics = zeros(2,numel(s.names));
    for j = 1:numel(s.names)
        cols = s.columns(:,j);
        P = BR(X(:,cols),Y,data(s.test,cols));
        s.metrics(:,j) = Evaluation(P,target(:,s.test));
    end
    records{i} = s;
end
study = [records{:}];
end

function [sq,ridge] = controls(Xw,X,Y,o)
% The first update uses unit residual weights for both loss functions.
% For squared loss, the second update keeps those weights at one.
assert(o.maxIt==2 && strcmp(o.init,'ridge') && o.gamma>0 && o.beta>0);
o.maxIt = 1;
[~,first] = READER(Xw,X,Y,o);
if ~strcmp(first.initialization,'ridge')
    error('READER:Ablation','A nonzero ridge initialization is required.');
end
[n,d] = size(X);
[~,~,~,opts] = reader_options(Xw,X,Y,o);
T = o.gamma*reader_graph(Y',opts.p,'cosine');
V = (T+speye(n))\(X*first.W);
g = 0.5./sqrt(o.alpha^2*sum(first.W.^2,2)+eps);
G = o.beta*(Xw'*(reader_graph(Xw,opts.p,'heat',opts.sigma)*Xw));
A = X'*X+(G+G')/2;
A(1:d+1:end) = A(1:d+1:end)+o.alpha^2*g';
W = A\(X'*V);
[~,sq] = sort(sum(W.^2,2),'descend');
if nargout>1
    y = bsxfun(@minus,Y',mean(Y',1));
    [~,~,P] = svd(y,'econ');
    r = min(opts.rank,size(P,2));
    initial = reader_proxy(X,y*P(:,1:r),'ridge');
    [~,ridge] = sort(sum(initial.^2,2),'descend');
end
end

function restoreSession(before,savedPath)
rng(before);
path(savedPath);
end
