function results = demo()
%DEMO Five-fold READER example on Enron, with no external dependencies.
% The original demonstration labeled 30% and retained 30% of features.
% Use benchmark_reader('data/enron.mat') for the 60% tuning comparison.
root = fileparts(mfilename('fullpath'));
opts = struct('mode','baseline','rate',.3,'dim',.3,'seed',2017);
results = benchmark_reader(fullfile(root,'data','enron.mat'),opts);
fprintf('\nEnron, five grouped folds, 30%% labeled, 30%% of features\n');
fprintf('Method     Macro F1 (SE)    Micro F1 (SE)\n');
for j = 1:numel(results(1).methods)
    methods = arrayfun(@(r) r.methods(j),results);
    scores = [[methods.macroF1];[methods.microF1]];
    mu = mean(scores,2);
    se = std(scores,0,2)/sqrt(numel(results));
    fprintf('%-9s  %.4f (%.4f)  %.4f (%.4f)\n',methods(1).name,mu(1),se(1),mu(2),se(2));
end
end
