function study = benchmark_stability(file,folds,seed,rate,budget,weight)
%BENCHMARK_STABILITY Compare feature orders and fixed-classifier predictions.
%   study = benchmark_stability('data/enron.mat') uses seed 83291, five
%   grouped folds, 30% labeled training groups and 60% of input columns.
%   The order of the five arms matches READER_stable. Compare columns 1
%   and 5 for the original and stabilized rankings. Each prediction uses
%   raw selected features, unweighted binary relevance and cutoff zero.
%   The optional sixth argument gives the dispersion weight in [0,0.5].
%   It defaults to 0.5 and changes only the fifth arm.
%   Each record stores labeled and unlabeled training indices, held-out
%   indices, orders, ranking scores, selected columns and predictions.
if nargin<1, file = fullfile(fileparts(fileparts(mfilename('fullpath'))),'data','enron.mat'); end
if nargin<2, folds = 1:5; end
if nargin<3, seed = 83291; end
if nargin<4, rate = .30; end
if nargin<5, budget = .60; end
if nargin<6, weight = .5; end
validateattributes(budget,{'numeric'},{'real','scalar','positive','<=',1});
saved = path;
restore = onCleanup(@() path(saved)); %#ok<NASGU>
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'func'),fullfile(root,'eval'));
[data,labels,splits] = reader_folds(file,seed,folds,rate);
m = max(1,round(double(budget)*size(data,2)));
records = cell(1,numel(splits));
for j = 1:numel(splits)
    s = splits(j);
    X = data(s.labeled,:);
    Y = labels(:,s.labeled);
    U = data(s.unlabeled,:);
    [~,s.profile] = READER_stable(X,Y,U,s.seed,weight);
    s.columns = s.profile.orders(1:m,:);
    s.predictions = false(size(Y,1),numel(s.test),5);
    s.truth = labels(:,s.test)>0;
    s.metrics = zeros(2,5);
    for i = 1:5
        c = s.columns(:,i);
        s.predictions(:,:,i) = BR(X(:,c),Y,data(s.test,c))>0;
        s.metrics(:,i) = Evaluation(s.predictions(:,:,i),s.truth);
    end
    records{j} = s;
end
study = [records{:}];
end
