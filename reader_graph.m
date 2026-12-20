function [L,d,S] = reader_graph(X,p,kind,sigma)
%READER_GRAPH Sparse unnormalized Laplacian for READER.
% [L,d,S] = reader_graph(X,p,'heat') uses exp(-squaredDistance/2).
% A fourth argument sets the paper's sigma in exp(-squaredDistance/sigma^2).
% Use 'cosine' for label rows. A zero row has zero cosine similarity.
% Both graphs choose up to p other rows by Euclidean distance. A tie
% favors the smaller row index. S takes the union of directed neighbors.
% The column vector d holds degrees and L = diag(d) - S.

if ~(isnumeric(X) || islogical(X)) || ~ismatrix(X) || isempty(X) || ...
        ~isreal(X) || any(isnan(X(:))) || any(isinf(X(:)))
    error('READER:GraphData','Supply a nonempty, finite, real sample matrix.');
end
validateattributes(p,{'numeric'},{'real','scalar','positive','integer','finite'});
if isa(kind,'string') && isscalar(kind), kind = char(kind); end
if ~ischar(kind) || ~isrow(kind) || ~any(strcmp(kind,{'heat','cosine'}))
    error('READER:GraphType','Graph type must be heat or cosine.');
end
heat = strcmp(kind,'heat');
if nargin < 4
    bandwidth = 2; % Original release, t = 1.
else
    validateattributes(sigma,{'numeric'},{'real','scalar','positive','finite'});
    bandwidth = double(sigma)^2;
    if bandwidth == 0 || ~isfinite(bandwidth)
        error('READER:GraphScale','The squared bandwidth must be finite and positive.');
    end
end

n = size(X,1);
p = min(double(p),n-1);
if p == 0
    S = sparse(n,n);
    L = S;
    d = zeros(n,1);
    return
end
X = double(X);
% Low-density indicator data have exact integer distances. Sparse products
% avoid work on absent features, and centering would fill many zero entries.
if ~issparse(X) && nnz(X) <= 0.025*numel(X) && all(nonzeros(X)==1)
    X = sparse(X);
end
original = X;
if heat && ~issparse(X)
    % Remove a common offset before forming squared distances.
    X = bsxfun(@minus,X,X(1,:));
end
norm2 = full(sum(X.*X,2));
if any(norm2 > realmax/4)
    error('READER:GraphScale','Rescale the rows to avoid distance overflow.');
end
if ~heat, lengths = sqrt(norm2); end
neighbors = zeros(p,n);
weights = zeros(p,n);
partialSort = exist('mink','builtin')~=0;
% Large offsets in sparse columns or an outlying centering row can
% destroy small distances in the norm/dot product identity.
direct = heat && max(norm2)*sqrt(eps)>bandwidth;

% Limit each dense pairwise work array to about 8 MiB, or one column.
blockSize = max(1,floor(2^20/n));
for first = 1:blockSize:n
    q = first:min(n,first+blockSize-1);
    offset = (0:numel(q)-1)*n;
    if direct
        dist = directDistances(original,q);
    else
        dist = full(X * X(q,:).');
        if ~heat, dots = dist; end
        dist = max(0,bsxfun(@plus,norm2,norm2(q).') - 2*dist);
    end
    dist(q+offset) = Inf; % Exclude self even when many rows coincide.
    if partialSort
        [values,ids] = mink(dist,p,1);
    elseif p <= 16
        % The usual p = 5 needs only a few linear scans.
        ids = zeros(p,numel(q));
        values = zeros(p,numel(q));
        for j = 1:p
            [values(j,:),ids(j,:)] = min(dist,[],1);
            dist(ids(j,:)+offset) = Inf;
        end
    else
        [values,ids] = sort(dist,1);
        ids = ids(1:p,:);
        values = values(1:p,:);
    end
    neighbors(:,q) = ids;
    if heat
        weights(:,q) = exp(-values/bandwidth);
    else
        % Reuse only the selected dot products, without a second Gram matrix.
        denom = bsxfun(@times,reshape(lengths(ids),size(ids)),lengths(q).');
        values = dots(bsxfun(@plus,ids,offset));
        values(denom == 0) = 0;
        denom(denom == 0) = 1;
        weights(:,q) = min(1,max(0,values./denom));
    end
end
source = repmat(1:n,p,1);
S = sparse(source(:),neighbors(:),weights(:),n,n);
S = max(S,S.');
d = full(sum(S,2));
L = spdiags(d,0,n,n) - S;
end

function dist = directDistances(X,q)
% Bound temporary storage even when replicating a dense row of sparse X.
[n,d] = size(X);
batch = max(1,floor(2^20/d));
dist = zeros(n,numel(q));
for j = 1:numel(q)
    for first = 1:batch:n
        idx = first:min(n,first+batch-1);
        delta = X(idx,:) - repmat(X(q(j),:),numel(idx),1);
        dist(idx,j) = sum(delta.*delta,2);
    end
end
end
