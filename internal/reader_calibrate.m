function result = reader_calibrate(scores,truth,train)
%READER_CALIBRATE Fit cutoffs on validation margins, after fixing features.
% Use a shared threshold first. Allow separate cutoffs for frequency
% bands with enough support to avoid fitting one threshold per label.
cuts = [0 -.1 -.2 -.3 -.4 -.5 -.6 -.7 -.8 -.9 .1 .2];
seen = any(train>0,2);
result = struct('quality',-Inf,'f1',zeros(2,1),'threshold',0,'atLeastOne',false);
for repair = [false true]
    for cut = cuts
        result = consider(result,scores,truth,seen,cut,repair);
    end
end
% Start from the global optimum. Each band may improve the joint score.
% Mask membership is frozen at selection time for subsequent prediction.
freq = mean(train>0,2);
band = 1 + (freq>=.01) + (freq>=.05);
for group = 1:3
    members = seen & band==group;
    if nnz(members)<3 || all(members==seen) || nnz(truth(members,:))<10
        continue
    end
    candidate = result;
    cutoff = result.threshold + zeros(size(freq));
    for cut = cuts
        cutoff(members) = cut;
        candidate = consider(candidate,scores,truth,seen,cutoff,result.atLeastOne);
    end
    if candidate.quality>result.quality+0.002, result = candidate; end
end
end

function best = consider(best,scores,truth,seen,cut,repair)
P = reader_decide(scores,cut,repair,seen);
f = Evaluation(P,truth);
if mean(f)>best.quality
    best = struct('quality',mean(f),'f1',f,'threshold',cut,'atLeastOne',repair);
end
end
