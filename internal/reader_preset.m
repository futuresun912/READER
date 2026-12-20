function opts = reader_preset(seed)
%READER_PRESET One common ranking for all feature budgets.
opts = struct('alpha',1,'beta',0.1,'gamma',0.1,'k',0.9, ...
    'init','ridge','maxIt',2,'epsIt',0,'seed',seed);
end
