function restore = setup_READER(scope)
%SETUP_READER Load the checkout for MATLAB or GNU Octave.
%   setup_READER adds the root, helpers, classifiers, metrics, tests and
%   benchmarks. The legacy classifier and graph libraries are excluded.
%   guard = setup_READER() restores the previous path when guard is cleared.
%   Public model functions use 'core' to load only their dependencies.
root = fileparts(mfilename('fullpath'));
helpers = fullfile(root,'internal');
classifiers = fullfile(root,'func');
metrics = fullfile(root,'eval');
if nargin==0, scope = 'all'; end
if strcmp(scope,'core')
    % Avoid path changes in nested calls and after explicit setup.
    if strcmp(which('reader_prepare'),fullfile(helpers,'reader_prepare.m')) && ...
            strcmp(which('BR'),fullfile(classifiers,'BR.m')) && ...
            strcmp(which('Evaluation'),fullfile(metrics,'Evaluation.m'))
        restore = [];
        return
    end
    folders = {helpers,classifiers,metrics};
elseif strcmp(scope,'all')
    folders = {root,helpers,classifiers,metrics, ...
        fullfile(root,'benchmarks'),fullfile(root,'tests')};
else
    error('READER:Setup','Use the default setup or the core scope.');
end
if nargout
    previous = path;
    restore = onCleanup(@() path(previous));
end
addpath(folders{:});
end
