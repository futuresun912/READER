function score = Macro_F1(test_targets,predict_targets)
%MACRO_F1 Macro F1 for label-by-sample matrices. See Evaluation.
result = Evaluation(predict_targets,test_targets);
score = result(1);
end
