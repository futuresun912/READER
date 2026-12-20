function test_reader_graph()
%TEST_READER_GRAPH Check both sparse Laplacians against direct distances.
X = reshape(1+sin((1:133)*sqrt(2)),19,7);
for kind = {'heat','cosine'}
    for p = [1 5 17 100]
        checkGraph(X,p,kind{1});
        checkGraph(sparse(X),p,kind{1});
    end
    checkGraph([0 0],5,kind{1});
    checkGraph([1 0; 1 0; 0 1; 0 0; -1 0],3,kind{1});
end

% Labels select neighbors by Euclidean distance before cosine weighting.
% Row 1 and row 3 are collinear but each is closer to a different row.
Y = [1 0; 1 1; 8 0; 8 1; 0 0];
[~,~,S] = reader_graph(Y,1,'cosine');
assert(S(1,3) == 0 && abs(S(1,2)-1/sqrt(2)) < 1e-14);
assert(nnz(S(5,:)) == 0);
checkGraph(logical(Y),2,'cosine');

% The paper's sigma=1 and the release's default bandwidth differ.
[~,~,A] = reader_graph([0;1],1,'heat');
[~,~,B] = reader_graph([0;1],1,'heat',1);
assert(abs(A(1,2)-exp(-0.5)) < 1e-14 && abs(B(1,2)-exp(-1)) < 1e-14);
checkGraph(1e10+[0;1;4;6],1,'heat');
checkGraph(sparse(1e10+[0;1;4;6]),1,'heat');
checkGraph(sparse([1e10+[0;1;4;6] [1;0;1;0]]),2,'heat');
checkGraph([1e10;0;1;4;6],1,'heat');
checkGraph(sparse([0;1e10;1e10+1;1e10+4;1e10+6]),1,'heat');

% Low-density binary feature and label graphs keep exact distance ties.
Z = zeros(40,120);
Z(1:41:1600) = 1;
Z(:,end) = 1;
for kind = {'heat','cosine'}
    checkGraph(Z,5,kind{1});
    checkGraph(sparse(Z),5,kind{1});
end

% Multiple query blocks, including a singleton tail. With all rows tied,
% each row except the first selects row 1. Row 1 selects row 2.
n = 1774;
[~,d,S] = reader_graph(ones(n,1),1,'cosine');
assert(nnz(S) == 2*(n-1) && isequal(d,[n-1;ones(n-1,1)]));

mustFail(@() reader_graph([1;NaN],2,'heat'));
mustFail(@() reader_graph(sparse([1;Inf]),2,'cosine'));
mustFail(@() reader_graph(X,1.5,'heat'));
mustFail(@() reader_graph(X,0,'cosine'));
mustFail(@() reader_graph(X,2,'other'));
mustFail(@() reader_graph(X,2,'heat',0));
fprintf('READER graph tests passed.\n');
end

function checkGraph(X,p,kind)
[L,d,S] = reader_graph(X,p,kind);
X = full(double(X));
n = size(X,1);
A = zeros(n);
for i = 1:n
    dist = sum(bsxfun(@minus,X,X(i,:)).^2,2);
    dist(i) = Inf;
    [~,idx] = sort(dist);
    for j = reshape(idx(1:min(p,n-1)),1,[])
        if strcmp(kind,'heat')
            A(i,j) = exp(-dist(j)/2);
        elseif norm(X(i,:))*norm(X(j,:)) > 0
            A(i,j) = max(0,dot(X(i,:),X(j,:))/(norm(X(i,:))*norm(X(j,:))));
        end
    end
end
A = max(A,A.');
assert(issparse(L) && issparse(S) && isequal(size(d),[n 1]));
assert(nnz(diag(S)) == 0 && isequal(S,S.') && all(nonzeros(S) > 0));
assert(norm(S-A,inf) < 1e-11 && norm(d-sum(A,2),inf) < 1e-11);
assert(norm(L-(diag(sum(A,2))-A),inf) < 1e-11);
end

function mustFail(call)
try
    call();
catch
    return
end
error('READER:GraphTest','Expected invalid graph arguments to fail.');
end
