function [pred,scores] = READER_predict(model,X,layout)
%READER_PREDICT Apply frozen features, linear SVMs and validation rule.
% Predicted labels and signed margins have labels in rows, samples in
% columns. By default, X has the original width and column order.
% READER_predict(model,Z,'selected') accepts only the chosen columns.
% Supply Z in model.columns order, before any classifier transform.
scope = setup_READER('core'); %#ok<NASGU>
if nargin<3, layout = 'full'; end
if isa(layout,'string') && isscalar(layout), layout = char(layout); end
if ~ischar(layout) || ~isrow(layout) || ~any(strcmp(layout,{'full','selected'}))
    error('READER:Layout','Use full or selected input layout.');
end
width = model.width;
if strcmp(layout,'selected'), width = numel(model.columns); end
if ~(isnumeric(X)||islogical(X)) || ~isreal(X) || ~ismatrix(X) || ...
        size(X,2)~=width || any(~isfinite(X(:)))
    error('READER:Features','Supply finite test rows of the width specified by the input layout.');
end
if strcmp(layout,'full'), X = X(:,model.columns); end
Z = reader_transform(double(X),model.transform);
scores = bsxfun(@plus,Z*model.classifier.weights,model.classifier.bias)';
if any(~isfinite(scores(:)))
    error('READER:Numerics','Nonfinite decision values. Check the input scale.');
end
pred = reader_decide(scores,model.threshold,model.atLeastOne,model.classifier.seenPositive);
if model.classifier.signed, pred = 2*pred-1; end
end
