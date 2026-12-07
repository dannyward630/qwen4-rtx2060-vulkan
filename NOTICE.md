# Data and code notices

The llama.cpp patches modify source from the pinned ggml-org/llama.cpp revision. The upstream MIT notice is preserved in [LICENSE.upstream](LICENSE.upstream).

`bench/arc_sample.json` is a 40-question selection from the AI2 ARC-Challenge validation set, distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). It maps answer labels onto A-D, retains source IDs, and orders the sample with seed 728044. The API locations and SHA-256 digests used to select the sample are recorded in [arc_sources.json](bench/arc_sources.json). See the [AI2 dataset card](https://huggingface.co/datasets/allenai/ai2_arc) and the [ARC paper](https://arxiv.org/abs/1803.05457).

The remaining quality cases and throughput inputs are synthetic. The repository stores benchmark completion digests and correctness flags. The GGUF model is a separate upstream download.
