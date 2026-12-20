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
test_reader_benchmark;
testCalibration;
fprintf('READER tests passed.\n');
end

function testCalibration()
% Two frequency bands require different thresholds on this fixture.
train = zeros(6,100);
train(1:3,1:4) = 1;
train(4:6,1:50) = 1;
truth = zeros(6,10);
truth(:,1:5) = 1;
scores = [.2*truth(1:3,:)-.75; .2*truth(4:6,:)-.1];
r = reader_calibrate(scores,truth,train);
assert(r.quality==1 && numel(r.threshold)==6);
pred = reader_decide(scores,r.threshold,r.atLeastOne,any(train>0,2));
assert(isequal(pred,truth));
end
