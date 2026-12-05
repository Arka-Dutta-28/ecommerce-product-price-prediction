# E-Commerce Multimodal Price Prediction

Our solution to the **Amazon ML Challenge 2025** (October 2025), built by a team of 4: predict a product's price from its catalogue text and its image.

## Pipeline

1. **Download images.** `src/downloader.py` fetches every image asynchronously (aiohttp, 100 at a time, 15 s timeout) and saves it as `<sample_id>.jpg`. A failed download is logged and skipped.
2. **Summarise the text.** Qwen2.5-7B-Instruct, served with vLLM (temperature 0, at most 128 tokens), rewrites each catalogue entry into a short summary of product type, brand, quantity, quality indicators and special features.
3. **Encode and fuse** (`src/model.py`):
   - Text: `bert-base-uncased` on the summary (max 256 tokens), pooled output, 768 dimensions.
   - Image: ResNet-50 pretrained on ImageNet, final layer removed, 2048 dimensions.
   - Two tabular inputs: a missing-image flag (a missing image becomes an all-zero tensor) and a constant 1.0 placeholder.
   - Regression head on the 2818-dimensional concatenation: Linear(2818, 1024), ReLU, Dropout(0.3), Linear(1024, 512), ReLU, Linear(512, 1).
4. **Train** (`src/main.py`): both encoders are fine-tuned end to end with the head. The target is `log(1 + price)` and the loss is MSE on that log scale. AdamW, learning rate 1e-5, batch 256, 5 epochs, 80/20 train/validation split (seed 42).
5. **Select and predict.** After each epoch the predictions go back to prices with `expm1` and are scored with SMAPE, the competition metric. The checkpoint with the lowest validation SMAPE predicts the test set, and negative predictions are clipped to 0.

SMAPE, lower is better:

$$
\text{SMAPE} = \frac{100}{N} \sum_{i=1}^{N} \frac{|y_i - \hat{y}_i|}{(|y_i| + |\hat{y}_i|)/2}
$$

## Repository

| File | Contents |
|---|---|
| `src/main.py` | summarisation, dataset, training, validation and test prediction |
| `src/model.py` | the multimodal model |
| `src/downloader.py` | asynchronous image download |
| `src/utils.py` | image transforms and the SMAPE metric |

## Running

The competition data is not included. Put `train.csv` and `test.csv` (columns `sample_id`, `catalog_content`, `image_link`, and `price` for train) in `dataset/`, then run from the repository root:

```bash
pip install -r requirements.txt
python -m src.main
```

Summarisation needs a GPU that can hold Qwen2.5-7B under vLLM. Predictions are written to `test_out.csv`.

## Fixes made after the competition (December 2026)

The submitted version had three bugs, fixed here:

- The target was the raw price, but validation and test predictions applied `expm1` as if it were `log(1 + price)`. Training now uses `log1p(price)`.
- `SMAPELoss` applied `expm1` a second time, so the validation SMAPE overflowed. It now takes prices on the original scale.
- Test images were read from the training image folder. They now come from `dataset/test_imgs`.

Training batches are now shuffled. These fixes have not been run on the competition data, so no score is reported for them.

## License

MIT.
