function [Results,MetricList] = Evaluation(Pre_Labels,test_target)
%EVALUATION Macro and micro F1 for label-by-sample predictions.
%   Use +1 for positives and 0 or -1 for negatives. Absent labels
%   contribute zero to the macro average, including empty predictions.
truth = binary(test_target);
pred = binary(Pre_Labels);
if ~isequal(size(pred),size(truth))
    error('READER:Shape','Predictions and targets must have identical shape.');
end
twiceTP = 2*sum(truth & pred,2);
count = sum(truth,2)+sum(pred,2);
Results = full([mean(twiceTP./max(count,1)); sum(twiceTP)/max(sum(count),1)]);
MetricList = 'MacroF1 MicroF1';
end

function B = binary(A)
if ~(isnumeric(A)||islogical(A)) || ~ismatrix(A) || isempty(A) || ~isreal(A) || ...
        any(A(:)~=0 & A(:)~=1 & A(:)~=-1)
    error('READER:Labels','Supply a nonempty binary prediction or label matrix.');
end
B = A==1;
end
