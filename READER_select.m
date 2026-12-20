function [order,config] = READER_select(X,Y,U,seed,ridgeScale)
%READER_SELECT Rank original columns without training a classifier.
%   order = READER_select(X,Y,U) uses a two-update ridge start for
%   Algorithm 2. X has labeled samples in rows, Y has labels in rows
%   and U holds unlabeled training rows (or []). Y may be 0/1 or -1/+1.
%   A fourth argument seeds the fallback for a degenerate warm start.
%
%   The fifth argument sets the relative ridge penalty (default 0.1).
%   Use 1 for stronger shrinkage. See docs/RANKING.md for paired tests.
%   Keep order(1:m) for any desired feature count m. The second output
%   gives the exact options for READER([X;U],X,Y,config). Use READER
%   directly to change the optimization parameters. See also READER_fit.
scope = setup_READER('core'); %#ok<NASGU>
if nargin<3, U = []; end
if nargin<4, seed = 2017; end
validateattributes(seed,{'numeric'},{'scalar','real','integer','>=',0,'<=',2^32-1});
[X,Y,U] = reader_training(X,Y,U);
config = reader_preset(double(seed));
if nargin>=5
    validateattributes(ridgeScale,{'numeric'},{'real','scalar','positive','finite'});
    if ridgeScale~=0.1, config.ridgeScale = full(double(ridgeScale)); end
end
order = READER([X;U],X,Y,config);
end
