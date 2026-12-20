function [ranks,best,selected,scores,history,steps] = reader_search(A,YA,U,B,YB,m,opts)
%READER_SEARCH Compare rankings before any classifier calibration.
% Every candidate uses the same graphs, feature budget and raw SVM.
scales = opts.ridgeScale;
if isequal(scales,'auto'), scales = [0.1 1]; end
presets = numel(scales);
grid = [1 .1 .1 .5 3 2; 1 .1 10 .5 2 2; 1 .1 10 .1 1 8];
count = presets + size(grid,1)*opts.search;
history = zeros(1,opts.trials);
[pool,A,YA,defaults] = reader_options([A;U],A,YA);
solve = reader_prepare(pool,A,YA,defaults);
clear pool
records = cell(1,count+opts.trials);
best = 1;
steps = 0;
for i = 1:numel(records)
    % Automatic scaling adds one preset. Extra grid and Optuna candidates
    % still use the first scale. Every comparison uses the same split.
    scale = scales(1);
    if i<=presets
        config = reader_preset(opts.seed);
        scale = scales(i);
    elseif i<=count
        config = rankingOptions(grid(i-presets,:),opts.seed);
    else
        config = rankingOptions(propose(opts.seed,history(1:i-count-1)),opts.seed);
    end
    if strcmp(config.init,'ridge') && scale~=0.1
        config.ridgeScale = scale;
    end
    solver = defaults;
    for name = fieldnames(config)'
        key = name{1};
        solver.(key) = config.(key);
    end
    solver.rank = max(1,round(solver.k*size(YA,1)));
    order = solve(solver);
    steps = steps + solver.maxIt;
    cols = order(1:m);
    [pred,score] = BR(A(:,cols),YA,B(:,cols));
    f1 = Evaluation(pred,YB);
    records{i} = struct('quality',mean(f1),'f1',f1,'threshold',0, ...
        'atLeastOne',false,'options',config);
    if i>count, history(i-count) = mean(f1); end
    if i==1 || records{i}.quality>records{best}.quality
        best = i;
        selected = cols;
        scores = score;
    end
end
ranks = [records{:}];
end

function config = rankingOptions(row,seed)
starts = {'random','ridge','lasso'};
config = struct('alpha',row(1),'beta',row(2),'gamma',row(3), ...
    'k',row(4),'init',starts{row(5)},'maxIt',row(6),'epsIt',0,'seed',seed);
end

function row = propose(seed,scores)
script = fullfile(fileparts(fileparts(mfilename('fullpath'))),'scripts','reader_suggest.py');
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
    error('READER:Optuna','Check the Python interpreter and Optuna installation. See docs/BENCHMARKS.md.');
end
budget = [2 4 8];
row(6) = budget(row(6));
end
