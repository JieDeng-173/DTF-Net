# Checkpoints

The reported tests used the authors' fine-tuned weights. To run inference, supply compatible weights locally.

**Inference from raw frames (`python infer.py`).** Supply the external TMT Stage1 implementation, its initialization checkpoint (`--stage1`), and the full fine-tuned DTF-Net checkpoint (`--checkpoint`). After initialization, the script loads the full checkpoint, including both TMT Stage1 and the fusion network. The fine-tuned Stage1 generates the temporal restoration T used for fusion.

**Fusion with a precomputed T (`python -m dtf_net.infer`).** Generate T with the matching fine-tuned TMT Stage1 for the same observation window and target frame as D, M, and U. Supply either the full checkpoint or a compatible fusion-only state dictionary. When reading a full checkpoint, this entry point skips the `stage1.*` entries because T is already available. All fusion parameter names and tensor shapes must match the fusion model.
