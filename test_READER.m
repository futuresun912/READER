function test_READER(withOptuna)
%TEST_READER Run the portable test suite. Pass true to also check Optuna.
if nargin<1, withOptuna = false; end
root = fileparts(mfilename('fullpath'));
saved = path;
state = rng;
resetPath = onCleanup(@() path(saved)); %#ok<NASGU>
resetRng = onCleanup(@() rng(state)); %#ok<NASGU>
addpath(fullfile(root,'func'),fullfile(root,'eval'),fullfile(root,'tests'));
test_reader_graph;
test_reader_solver;
test_reader_alg1;
test_BR;
test_reader_fit(withOptuna);
fprintf('READER tests passed.\n');
end
