function [X,Y,splits] = reader_folds(file,seed,folds,rate)
%READER_FOLDS Keep identical feature rows together across all partitions.
validateattributes(seed,{'numeric'},{'scalar','integer','real','>=',0,'<=',2^32-6});
validateattributes(folds,{'numeric'},{'vector','nonempty','integer','real','>=',1,'<=',5});
validateattributes(rate,{'numeric'},{'scalar','real','positive','<=',1});
if numel(unique(folds))~=numel(folds)
    error('READER:Benchmark','Each requested fold must be distinct.');
end
a = load(file,'data','target');
if ~isfield(a,'data') || ~isfield(a,'target')
    error('READER:Benchmark','The MAT file needs data and target variables.');
end
[~,X,Y] = reader_options(a.data,a.data,a.target);
[~,~,group] = unique(X,'rows');
ng = max(group);
if ng<5, error('READER:Benchmark','At least five distinct rows are required.'); end
before = rng;
restore = onCleanup(@() rng(before)); %#ok<NASGU>
rng(double(seed),'twister');
part = zeros(ng,1);
part(randperm(ng)) = mod(0:ng-1,5)+1;
splits = cell(1,numel(folds));
for i = 1:numel(folds)
    fold = double(folds(i));
    splitSeed = double(seed)+fold;
    rng(splitSeed,'twister');
    trainGroups = find(part~=fold);
    order = trainGroups(randperm(numel(trainGroups)));
    n = max(1,round(double(rate)*numel(order)));
    splits{i} = struct('fold',fold,'seed',splitSeed, ...
        'labeled',find(ismember(group,order(1:n))), ...
        'unlabeled',find(ismember(group,order(n+1:end))), ...
        'test',find(part(group)==fold));
end
splits = [splits{:}];
end
