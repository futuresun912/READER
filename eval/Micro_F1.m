function score = Micro_F1(test_targets,predict_targets)
%MICRO_F1 Micro F1 for label-by-sample matrices. See Evaluation.
result = Evaluation(predict_targets,test_targets);
score = result(2);
end
