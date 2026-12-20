function P = reader_decide(scores,cut,atLeastOne,seenPositive)
%READER_DECIDE Shared or label-specific cutoffs with optional empty-set repair.
P = bsxfun(@gt,scores,cut);
if atLeastOne && any(seenPositive)
    empty = find(~any(P,1));
    if ~isempty(empty)
        available = find(seenPositive(:));
        [~,best] = max(scores(available,empty),[],1);
        P(available(best(:)) + (empty(:)-1)*size(P,1)) = true;
    end
end
P = double(P);
end
