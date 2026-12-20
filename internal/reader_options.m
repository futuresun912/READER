function [Xw,X,Y,o,signed] = reader_options(Xw,X,Y,o)
%READER_OPTIONS Validate the shared READER inputs and fill missing options.
% Xw and X have samples in rows. Each column of Y labels one row of X.
% Convert signed targets to indicator vectors before constructing graphs.

if nargin < 4, o = struct(); end
if ~isstruct(o) || ~isscalar(o)
    error('READER:Options','Supply one options structure.');
end
Xw = checkMatrix(Xw,'Xw');
X = checkMatrix(X,'X');
Y = checkMatrix(Y,'Y');
[Y,signed] = reader_labels(Y);
if size(X,1) > size(Xw,1) || size(X,2) ~= size(Xw,2) || size(Y,2) ~= size(X,1)
    error('READER:Dimensions','Expected Xw (N by d), X (n by d), Y (L by n) and n <= N.');
end

defaults = struct('alpha',1,'beta',0.1,'gamma',10,'k',0.1,'p',5, ...
    'ridgeScale',0.1,'maxIt',100,'epsIt',1e-3,'sigma',sqrt(2),'seed',[],'verbose',false, ...
    'init','random','W0',[],'checkpoints',[],'stopFcn',[]);
names = fieldnames(defaults);
unknown = setdiff(fieldnames(o),names);
if ~isempty(unknown)
    error('READER:Options','Unknown solver option "%s".',unknown{1});
end
for j = 1:numel(names)
    key = names{j};
    if ~isfield(o,key), o.(key) = defaults.(key); end
end

for name = {'alpha','beta','gamma','k','p','maxIt','epsIt','sigma','ridgeScale'}
    key = name{1};
    validateattributes(o.(key),{'numeric'},{'real','scalar','finite'},mfilename,key);
    o.(key) = full(double(o.(key)));
end
if o.alpha <= 0 || o.sigma <= 0 || o.beta < 0 || o.gamma < 0 || o.epsIt < 0
    error('READER:Options','Use positive alpha and sigma and nonnegative beta, gamma and epsIt.');
end
if o.ridgeScale<=0
    error('READER:Options','ridgeScale must be strictly positive.');
end
if o.k <= 0 || o.k > 1
    error('READER:Options','k must be a proportion in (0,1].');
end
o.rank = max(1,round(o.k*size(Y,1)));
validateattributes(o.p,{'double'},{'integer','positive'},mfilename,'p');
validateattributes(o.maxIt,{'double'},{'integer','positive'},mfilename,'maxIt');
if ~isnumeric(o.seed) || ~isempty(o.seed)
    validateattributes(o.seed,{'numeric'},{'real','scalar','integer','>=',0,'<=',2^32-1}, ...
        mfilename,'seed');
    o.seed = full(double(o.seed));
end
validateattributes(o.verbose,{'numeric','logical'},{'real','scalar'},mfilename,'verbose');
if o.verbose ~= 0 && o.verbose ~= 1
    error('READER:Options','verbose must be false or true.');
end
o.verbose = logical(o.verbose);
if isa(o.init,'string') && isscalar(o.init), o.init = char(o.init); end
if ~ischar(o.init) || ~isrow(o.init) || isempty(o.init)
    error('READER:Options','Use a single initialization name.');
end
if ~isempty(o.W0)
    o.W0 = checkMatrix(o.W0,'W0');
end
if ~isempty(o.stopFcn) && (~isa(o.stopFcn,'function_handle') || isempty(o.checkpoints))
    error('READER:Callback','Use a function handle and at least one checkpoint.');
end
if ~isnumeric(o.checkpoints) || ~isempty(o.checkpoints)
    validateattributes(o.checkpoints,{'numeric'}, ...
        {'vector','real','integer','positive','<=',o.maxIt},mfilename,'checkpoints');
    o.checkpoints = full(double(o.checkpoints(:)'));
    if any(diff(o.checkpoints) <= 0)
        error('READER:Options','Supply strictly increasing checkpoint iterations.');
    end
end
end

function A = checkMatrix(A,name)
if ~(isnumeric(A) || islogical(A)) || ~ismatrix(A) || isempty(A) || ...
        ~isreal(A) || any(isnan(A(:))) || any(isinf(A(:)))
    error('READER:Data','%s must be a nonempty real matrix with finite entries.',name);
end
A = double(A);
end
