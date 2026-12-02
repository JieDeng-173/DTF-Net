# Training and data preparation

Group frames by scene and order them chronologically. For zero-based target i
in a scene of length n >= 20, start the window at min(max(i-10,0),n-20);
select output i-start from TMT Stage1. At the ends, shift the whole window.
Generate D by external [Diffeomorphic Template registration](https://github.com/donglao/DiffeomorphicTemplate).
Run [TMT Stage1](https://xg416.github.io/TMT/) on the same raw window. After
joint fine-tuning, compute T using the temporal parameters of that checkpoint.
Preserve the floating-point temporal output for numerical comparison. Writing
T to 8-bit PNG introduces quantization.

The registration stage also supplies horizontal and vertical displacements
and the aligned RGB frames. In MATLAB call
`[M,U] = prepare_priors(flowAll,alignedRGB)` with scripts/ on the path.
M averages displacement magnitude over time. U averages channel-wise temporal
sample variance over RGB. Each map is divided by its own finite nonnegative
nearest-rank 99th percentile, clipped and rounded to uint8. Save each with
imwrite. The final template alone does not contain these intermediates.

## Cached fusion

Write one JSON object per line for each independent split. Paths resolve from
the working directory. Each row identifies one target. For example:

    {"id":"seq_000000","template":"data/D.png","temporal":"data/T.png","flow_magnitude":"data/M.png","uncertainty":"data/U.png","target":"data/gt.png"}

Use same-size RGB D, T and still-water GT, and single-channel M and U. The
loader decodes 8-bit images into [0,1] floats. The training loader resizes
priors to the frame size. For inference supply spatially aligned, equal-size
inputs. GT is required for training and validation and optional for batch
inference. The cached interface is an additional release convenience.
Training on cached T cannot update the temporal encoder in the external TMT.

    python train.py --cached --train-manifest train.jsonl --val-manifest val.jsonl --output runs/fusion --phase fusion --epochs 100 --batch-size 1 --patch-size 256 --amp
    python -m dtf_net.batch --manifest test.jsonl --checkpoint runs/fusion/best.pth --output results/test

## Experimental training and evaluation

For the original procedure, obtain the external Stage1 implementation and
compatible initial weights. Build separate raw-window manifests. Each scene
cache has ordered seq_* folders with template_rgb.png, flow_magnitude.png,
uncertainty.png and input_center.png/gt.png or corresponding mapping records.
Example for one split:

    python build_manifest.py --cache-root data/train --output train.jsonl

Run the following with your external paths. Validation PSNR is computed after
each epoch. The stochastic crop and two independent flips apply to all inputs.
No fixed seed is set by the original launcher. AdamW uses constant learning
rates and weight decay 0.01. The loss sums pixel Charbonnier, gradient
Charbonnier (0.1) and mean absolute residual (0.01), with epsilon 0.001.

    python train.py --train-manifest train.jsonl --val-manifest val.jsonl --tmt-code-root external/TMT --stage1 weights/stage1.pth --output runs/fusion --epochs 100 --batch-size 1 --amp
    python train.py --train-manifest train.jsonl --val-manifest val.jsonl --tmt-code-root external/TMT --stage1 weights/stage1.pth --phase joint --resume runs/fusion/best.pth --output runs/joint --epochs 30 --batch-size 1 --amp
    python infer.py --manifest test.jsonl --tmt-code-root external/TMT --stage1 weights/stage1.pth --checkpoint runs/joint/best.pth --output results/test
    python evaluate_restoration_metrics.py --result-root results/test --skip-lpips

For ablations, train separate runs using --no-flow, --no-uncertainty,
--no-residual, --fusion-mode average or --image-fusion-mode average.
Use infer.py with the matching experimental checkpoint. Evaluate on the same
targets and references. The cached inference CLI expects the full gated model.
