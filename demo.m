function study = demo()
%DEMO Compare READER with random subsets and all features on Enron.
% Use benchmark_reader('data/enron.mat') for the calibrated model.
scope = setup_READER(); %#ok<NASGU>
root = fileparts(mfilename('fullpath'));
study = benchmark_features(fullfile(root,'data','enron.mat'));
fprintf('\nEnron | 5 grouped folds | 30%% labeled | fixed linear SVMs\n');
fprintf('             READER                Random\n');
fprintf('Features     Macro-F1  Micro-F1    Macro-F1  Micro-F1\n');
for j = 1:numel(study(1).budgets)
    a = arrayfun(@(s) s.selected(j),study);
    b = arrayfun(@(s) s.random(j),study);
    fprintf('%3d%%         %.4f    %.4f      %.4f    %.4f\n', ...
        round(100*study(1).budgets(j)),mean([a.macroF1]),mean([a.microF1]), ...
        mean([b.macroF1]),mean([b.microF1]));
end
fullSet = [study.all];
fprintf('All columns  %.4f    %.4f\n',mean([fullSet.macroF1]),mean([fullSet.microF1]));
end
