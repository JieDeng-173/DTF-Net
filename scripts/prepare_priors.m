function [M,U] = prepare_priors(flowAll,alignedRGB)
% flowAll: H x W x 2 x frames. alignedRGB: H x W x 3 x frames.
flowMagnitude = mean(sqrt(flowAll(:,:,1,:).^2 + flowAll(:,:,2,:).^2),4,'omitnan');
uncertainty = mean(var(alignedRGB,0,4,'omitnan'),3,'omitnan');
M = uint8(round(255*normalize_prior(flowMagnitude)));
U = uint8(round(255*normalize_prior(uncertainty)));
end
function prior = normalize_prior(value)
value = double(value);
finiteValues = value(isfinite(value) & value >= 0);
if isempty(finiteValues)
    prior = zeros(size(value));
    return;
end
finiteValues = sort(finiteValues(:));
index = max(1,min(numel(finiteValues),ceil(0.99*numel(finiteValues))));
scale = finiteValues(index);
if ~isfinite(scale) || scale <= eps
    prior = zeros(size(value));
else
    prior = value/scale;
    prior(~isfinite(prior)) = 0;
    prior = min(max(prior,0),1);
end
end
