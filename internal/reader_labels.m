function [Y,signed] = reader_labels(Y)
%READER_LABELS Normalize one consistent binary encoding to indicators.
signed = any(Y(:)==-1);
if signed
    if any(abs(Y(:))~=1)
        error('READER:Labels','Use either 0/1 or -1/+1 throughout the target matrix.');
    end
    Y = double(Y>0);
elseif any(nonzeros(Y)~=1)
    error('READER:Labels','Use either 0/1 or -1/+1 throughout the target matrix.');
end
end
