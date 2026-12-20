function [pred,scores] = READER_predict(model,X)
%READER_PREDICT Apply frozen features, linear SVMs and validation rule.
% Predicted labels and signed margins have labels in rows, samples in
% columns. X has the original input width, before feature selection.
if ~(isnumeric(X)||islogical(X)) || ~isreal(X) || ~ismatrix(X) || ...
        size(X,2)~=model.width || any(~isfinite(X(:)))
    error('READER:Features','Supply finite test rows in the training feature space.');
end
Z = reader_transform(double(X(:,model.columns)),model.transform);
scores = bsxfun(@plus,Z*model.classifier.weights,model.classifier.bias)';
if any(~isfinite(scores(:)))
    error('READER:Numerics','Nonfinite decision values. Check the input scale.');
end
pred = reader_decide(scores,model.threshold,model.atLeastOne,model.classifier.seenPositive);
if model.classifier.signed, pred = 2*pred-1; end
end
