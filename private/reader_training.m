function [X,Y,U,signed] = reader_training(X,Y,U)
%READER_TRAINING Validate labeled and unlabeled inputs before concatenation.
[~,X,Y,~,signed] = reader_options(X,X,Y);
if isnumeric(U) && isequal(size(U),[0 0])
    U = zeros(0,size(X,2));
end
if ~(isnumeric(U)||islogical(U)) || ~isreal(U) || ~ismatrix(U) || ...
        size(U,2)~=size(X,2) || any(~isfinite(nonzeros(U)))
    error('READER:Features','U must be [] or finite, real rows of the same width as X.');
end
U = double(U);
end
