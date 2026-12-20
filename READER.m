function [idF,stats] = READER(Xw,X,Y,opts)
%READER Rank features by Algorithm 2 of Sun, Kudo and Kimura (2017).
%   order = READER(Xw,X,Y,opts) takes all TRAINING rows Xw, labeled rows
%   X and a labels-by-labeled-rows matrix Y. Use 0/1 or -1/+1 labels.
%   Select columns order(1:m). All outputs refer to the original columns.
%
%   alpha=1, beta=.1, gamma=10, k=.1 (fraction of labels), p=5 neighbors.
%   maxIt=100 caps the number of updates. epsIt=1e-3, or 0 for fixed work.
%   sigma=sqrt(2) reproduces the release heat width. Set sigma=1 for
%   the paper convention. gamma=0 fits Y' directly without an embedding.
%   ridgeScale multiplies ||X||_F^2/min(n,d) in the ridge start only.
%   Default 0.1. The warm start does not change the READER objective.
%   init='random' (default), 'ridge' or 'lasso'. An explicit W0 overrides
%   init. Set seed for a repeatable random start without changing caller RNG.
%   [order,stats] also returns W,V, scores, objective, status and iterations.
%   Set checkpoints to increasing step numbers to retain feature orders.
%   Optional stopFcn(order,it) returns true to stop at a nonterminal checkpoint.
%   'converged' means the objective change met epsIt. With gamma > 0,
%   W = V = 0 minimizes the relaxed objective. stats.relaxedGap reports
%   the final objective minus this minimum, or [] for fixed labels.
%   See docs/CLAIMS.md for the difference from the constrained problem.
scope = setup_READER('core'); %#ok<NASGU>
if nargin<4, opts = struct(); end
[Xw,X,Y,o] = reader_options(Xw,X,Y,opts);
solve = reader_prepare(Xw,X,Y,o);
if nargout>1
    [idF,stats] = solve(o);
else
    idF = solve(o);
end
end
