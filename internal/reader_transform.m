function [Z,map] = reader_transform(X,map)
%READER_TRANSFORM Fit a scale on training data or apply a stored scale.
if ischar(map)
    map = struct('kind',map);
    switch map.kind
        case 'tfidf'
            map.scale = 1+log((1+size(X,1))./(1+full(sum(X~=0,1))));
        case 'standard'
            map.center = full(mean(X,1));
            map.scale = full(std(X,0,1));
            map.scale(map.scale<1e-12) = 1;
        case {'raw','unit'}
        otherwise
            error('READER:Transform','Unknown classifier transform.');
    end
end
Z = X;
switch map.kind
    case 'standard'
        Z = bsxfun(@rdivide,bsxfun(@minus,X,map.center),map.scale);
    case {'unit','tfidf'}
        if strcmp(map.kind,'tfidf'), Z = bsxfun(@times,Z,map.scale); end
        normX = sqrt(full(sum(Z.^2,2)));
        normX(normX==0) = 1;
        Z = bsxfun(@rdivide,Z,normX);
end
end
