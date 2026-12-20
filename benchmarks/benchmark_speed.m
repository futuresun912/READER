function results = benchmark_speed(originalFolder,sceneFile,corelFile)
%BENCHMARK_SPEED Compare Algorithm 2 on matched ten-update training runs.
%   benchmark_speed() times this checkout on the bundled Enron data.
%   benchmark_speed(originalFolder) also runs a separate trusted checkout
%   of d678c9b. Optional second and third arguments name Scene and Corel5k
%   MAT files with samples in data rows and labels in target rows.
%
%   Timings include graph construction and ranking. They exclude the SVM,
%   parameter search and loading files. Use the same BLAS thread count.
%   Results contain raw seconds and median times, current first.
cwd = pwd;
oldPath = path;
oldRng = rng;
cleanup = onCleanup(@() restoreSession(cwd,oldPath,oldRng)); %#ok<NASGU>
root = fileparts(fileparts(mfilename('fullpath')));
folders = {root};
dataSets = {'Enron'};
files = {fullfile(root,'data','enron.mat')};
if nargin >= 2 && ~isempty(sceneFile)
    dataSets{2} = 'Scene';
    files{2} = sceneFile;
end
if nargin >= 3 && ~isempty(corelFile)
    dataSets{end+1} = 'Corel5k';
    files{end+1} = corelFile;
end
if nargin >= 1 && ~isempty(originalFolder)
    cd(originalFolder);
    assert(~strcmp(pwd,root),'Use a separate checkout of the original release.');
    folders{2} = pwd;
    addpath(fullfile(pwd,'func','dr'));
    cd(cwd);
end

seed = 2027;
updates = 10;
repeats = 3;
params = struct('alpha',1,'beta',0.1,'gamma',10,'k',0.1,'p',5, ...
    'epsIt',0,'seed',seed,'verbose',false);
records = cell(1,numel(files));
for d = 1:numel(files)
    cd(cwd);
    a = load(files{d},'data','target');
    assert(size(a.data,1)==size(a.target,2),'Unexpected data or label orientation.');
    rng(seed,'twister');
    order = randperm(size(a.data,1));
    train = order(1:floor(0.8*numel(order)));
    labeled = train(1:round(0.3*numel(train)));
    Xw = double(a.data(train,:));
    X = double(a.data(labeled,:));
    Y = double(a.target(:,labeled));
    m = size(X,2);
    seconds = zeros(numel(folders),repeats);
    ranks = zeros(m,numel(folders));
    for i = 1:numel(folders)
        % In MATLAB the working directory takes precedence over the path.
        cd(folders{i});
        clear READER
        assert(strcmp(which('READER'),fullfile(pwd,'READER.m')));
        if i==2
            clear constructW EuDist2 NormalizeFea
            assert(strcmp(which('constructW'),fullfile(pwd,'func','dr','constructW.m')));
        end
        % The old loop starts at 1 and stops before maxIt.
        opts = params;
        opts.maxIt = 2+(i==2);
        rng(seed,'twister');
        READER(Xw,X,Y,opts);
        opts.maxIt = updates+(i==2);
        for j = 1:repeats
            rng(seed,'twister');
            start = tic;
            if i==1
                [ranked,stats] = READER(Xw,X,Y,opts);
            else
                ranked = READER(Xw,X,Y,opts);
            end
            seconds(i,j) = toc(start);
            if i==1, assert(stats.iterations==updates); end
            assert(isequal(sort(ranked(:)),(1:m)'),'Expected a feature permutation.');
            if j>1, assert(isequal(ranks(:,i),ranked(:)),'Ranks changed across runs.'); end
            ranks(:,i) = ranked(:);
        end
    end
    med = median(seconds,2);
    row = struct('dataset',dataSets{d},'updates',updates,'seconds',seconds, ...
        'medianSeconds',med,'speedup',[],'topOverlap',[],'ranked',ranks);
    fprintf('%s, %d updates, current median %.6f s',dataSets{d},updates,med(1));
    if numel(folders)==2
        k = round(0.6*m);
        row.speedup = med(2)/med(1);
        row.topOverlap = numel(intersect(ranks(1:k,1),ranks(1:k,2)))/k;
        fprintf(', original %.6f s, %.3fx, overlap at 60%% %.4f', ...
            med(2),row.speedup,row.topOverlap);
    end
    fprintf('\n');
    records{d} = row;
end
results = [records{:}];
end

function restoreSession(cwd,oldPath,oldRng)
cd(cwd);
path(oldPath);
rng(oldRng);
clear READER constructW EuDist2 NormalizeFea
end
