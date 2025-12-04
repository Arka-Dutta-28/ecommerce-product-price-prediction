import asyncio
import vllm
import pandas as pd
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer
import os
from pathlib import Path
from sklearn.model_selection import train_test_split
from src.downloader import download_images_from_csv
from src.model import MultimodalPricePredictor, TEXT_EMBEDDING_DIM, IMAGE_EMBEDDING_DIM, TABULAR_FEATURE_DIM
from src.utils import get_image_transforms, SMAPELoss
from tqdm import tqdm


class ProductDataset(Dataset):
    def __init__(self, data_map, sample_ids, tokenizer, transforms, image_folder='dataset/train_imgs', max_len=256,
                 training=True):
        self.data_map = data_map
        self.tokenizer = tokenizer
        self.transforms = transforms
        self.max_len = max_len
        self.images_folder = image_folder
        # self.sample_ids = len(data_map.keys())
        self.sample_ids = sample_ids
        self.training = training

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, idx):
        sid = self.sample_ids[idx]

        if self.training:
            text, price = self.data_map[sid]
        else:
            text = self.data_map[sid][0]

        image_file_name = sid + '.jpg'

        encoding = self.tokenizer.encode_plus(
            text,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        image_save_path = os.path.join(self.images_folder, image_file_name)

        image = None
        if os.path.exists(image_save_path):
            try:
                image = Image.open(image_save_path).convert('RGB')
            except Exception:
                pass

        if image:
            image_tensor = self.transforms(image)
            missing_image_flag = torch.tensor([0.0], dtype=torch.float)
        else:
            image_tensor = torch.zeros(3, 224, 224, dtype=torch.float)

            missing_image_flag = torch.tensor([1.0], dtype=torch.float)

        ipq_feature = torch.tensor([1.0], dtype=torch.float)

        tabular_features = torch.cat([ipq_feature, missing_image_flag])

        if self.training:
            # log_price = torch.tensor(np.log1p(price), dtype=torch.float)
            log_price = torch.tensor(price, dtype=torch.float)
            # log_price = torch.tensor(np.random.randn(1), dtype=torch.float)

            return (
                encoding['input_ids'].squeeze(0),
                encoding['attention_mask'].squeeze(0),
                image_tensor,
                tabular_features,
                log_price
            )
        else:
            return (
                sid,
                encoding['input_ids'].squeeze(0),
                encoding['attention_mask'].squeeze(0),
                image_tensor,
                tabular_features
            )


def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0

    for batch_idx, batch in tqdm(enumerate(dataloader), total=len(dataloader)):
        input_ids, mask, pixel_values, tabular_features, log_price_true = batch
        input_ids = input_ids.to(device)
        mask = mask.to(device)
        pixel_values = pixel_values.to(device)
        tabular_features = tabular_features.to(device)
        log_price_true = log_price_true.to(device)

        optimizer.zero_grad()

        log_price_pred = model(input_ids, mask, pixel_values, tabular_features)

        loss = criterion(log_price_pred, log_price_true)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(input_ids)

    return total_loss / len(dataloader.dataset)


def evaluate_model(model, dataloader, smape_metric, device):
    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for batch_idx, batch in tqdm(enumerate(dataloader), total=len(dataloader)):
            input_ids, mask, pixel_values, tabular_features, log_price_true = batch
            input_ids = input_ids.to(device)
            mask = mask.to(device)
            pixel_values = pixel_values.to(device)
            tabular_features = tabular_features.to(device)

            log_price_pred = model(input_ids, mask, pixel_values, tabular_features)

            price_pred = torch.expm1(log_price_pred)
            price_true = torch.expm1(log_price_true)

            all_preds.append(price_pred.cpu())
            all_targets.append(price_true.cpu())

    final_preds = torch.cat(all_preds)
    final_targets = torch.cat(all_targets)

    final_smape = smape_metric(final_preds, final_targets) * 100
    return final_smape.item()


async def download(csv_path, output_path):
    await download_images_from_csv(
        csv_path,
        output_dir=output_path
    )


def create_map(csv_path, OUTPUT_JSON, TRAIN=True):
    import pandas as pd
    import json

    ID_COL = "sample_id"
    TEXT_COL = "summary"
    PRICE_COL = "price"

    df = pd.read_csv(csv_path)

    if TRAIN:
        data_map = {
            str(row[ID_COL]): [str(row[TEXT_COL]), float(row[PRICE_COL])]
            for _, row in df.iterrows()
        }

    else:
        data_map = {
            str(row[ID_COL]): [str(row[TEXT_COL])]
            for _, row in df.iterrows()
        }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(data_map, f, ensure_ascii=False, indent=2)

    print(f"Mapping saved to {OUTPUT_JSON}")
    print(f"Total entries: {len(data_map):,}")

    return data_map


def text_summarize(file, save_file_name="train.csv"):
    model_name = "Qwen/Qwen2.5-7B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    df = pd.read_csv(file)
    df_list = df.catalog_content.to_list()
    prompts = []
    for item in df_list:
        system_prompt = """
      You are given a product catalog entry. Summarize the information in a single, compact text that highlights the key features useful for predicting the price. Focus on the following:

      - Product Type (e.g., snack, seasoning, beverage)
      - Brand (e.g., Kraft, Takis, Walkers)
      - Quantity or Weight (e.g., 24 fl oz, 10 lb, 88.18 oz)
      - Quality Indicators (e.g., premium, imported, organic, traditional recipe)
      - Special Features (e.g., no synthetic colors, creamy, versatile, perfect for gifting)

      Avoid redundant words and phrases like "Bullet Point" or "Item Name".
      Catalog entry:
      """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": item}
        ]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        prompts.append(text)

    sampling_params = vllm.SamplingParams(temperature=0, max_tokens=128)
    llm = vllm.LLM(
        model=model_name,
    )
    outputs = llm.generate(prompts, sampling_params)

    # Save summaries
    df["summary"] = [o.outputs[0].text for o in outputs]
    df.to_csv("dataset/" + save_file_name, index=False)


if __name__ == '__main__':

    TRAIN_FILE = 'dataset/train.csv'
    TEST_FILE = 'dataset/test.csv'
    OUTPUT_FILE = 'test_out.csv'
    BATCH_SIZE = 256
    NUM_EPOCHS = 5
    LEARNING_RATE = 1e-5
    TRAIN_IMAGE_DOWNLOAD_FOLDER = 'dataset/train_imgs'
    TEST_IMAGE_DOWNLOAD_FOLDER = 'dataset/test_imgs'

    if not os.path.exists(TRAIN_IMAGE_DOWNLOAD_FOLDER):
        asyncio.run(download(TRAIN_FILE, TRAIN_IMAGE_DOWNLOAD_FOLDER))
    if not os.path.exists(TEST_IMAGE_DOWNLOAD_FOLDER):
        asyncio.run(download(TEST_FILE, TEST_IMAGE_DOWNLOAD_FOLDER))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ## vvlm df = df + summary
    text_summarize(file=TRAIN_FILE, save_file_name="train.csv")
    text_summarize(file=TEST_FILE, save_file_name="test.csv")
    # train_df.to_csv("dataset/train.csv")
    # test_df.to_csv("dataset/test.csv")

    print(f"Using device: {device}")

    train_map = create_map(
        TRAIN_FILE,
        "train_map"
    )

    test_map = create_map(
        TEST_FILE,
        "test_map",
        False
    )

    sample_ids = train_map.keys()
    train_sample_ids, val_sample_ids = train_test_split(
        list(sample_ids),
        test_size=0.2,
        random_state=42,
    )
    print(f"Dataset split: Train={len(train_sample_ids)}, Validation={len(val_sample_ids)}")

    tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
    image_transforms = get_image_transforms()

    train_dataset = ProductDataset(train_map, train_sample_ids, tokenizer, image_transforms,
                                   image_folder=TRAIN_IMAGE_DOWNLOAD_FOLDER)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4
    )

    val_dataset = ProductDataset(train_map, val_sample_ids, tokenizer, image_transforms,
                                 image_folder=TRAIN_IMAGE_DOWNLOAD_FOLDER)
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4
    )  # Validation should not shuffle

    batch = next(iter(train_loader))

    # print(tokenizer.batch_decode(batch[0], skip_special_tokens = True), batch[4], batch[2],)
    model = MultimodalPricePredictor().to(device)
    criterion = nn.MSELoss()
    smape_metric = SMAPELoss()
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)

    print("\n---Starting Training---")
    best_smape = float('inf')

    for epoch in range(NUM_EPOCHS):

        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)

        val_smape = evaluate_model(model, val_loader, smape_metric, device)

        print(f"Epoch {epoch + 1}/{NUM_EPOCHS} | Train Loss: {train_loss:.4f} | Validation SMAPE: {val_smape:.2f}%")

        # Checkpointing: based on SMAPE
        if val_smape < best_smape:
            best_smape = val_smape
            torch.save(model.state_dict(), 'best_model.pt')
            print(f"--- New best model saved with SMAPE: {best_smape:.2f}% ---")

    # Prediction on Test Set

    model.load_state_dict(torch.load('best_model.pt'))
    model.eval()
    test_sample_ids = list(test_map.keys())
    test_dataset = ProductDataset(test_map, test_sample_ids, tokenizer, image_transforms,
                                  image_folder=TRAIN_IMAGE_DOWNLOAD_FOLDER, training=False)
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4
    )

    test_predictions = []
    sample_ids = []

    print("\nGenerating Test Predictions...")
    with torch.no_grad():
        # for batch in test_loader:

        for batch_idx, batch in tqdm(enumerate(test_loader), total=len(test_loader)):
            sample_id_list, input_ids, mask, pixel_values, tabular_features = batch
            input_ids = input_ids.to(device)
            mask = mask.to(device)
            pixel_values = pixel_values.to(device)
            tabular_features = tabular_features.to(device)

            log_price_pred = model(input_ids, mask, pixel_values, tabular_features)

            # Convert log-predictions back to original price scale
            price_pred = torch.expm1(log_price_pred)

            # Ensure predictions are positive
            price_pred = torch.relu(price_pred)

            test_predictions.extend(price_pred.cpu().numpy())

            sample_ids.extend(sample_id_list)

    output_df = pd.DataFrame({
        'sample_id': sample_ids,
        'price': test_predictions
    })

    output_df.to_csv(OUTPUT_FILE, index=False)

    print(f"\nPrediction complete. Output saved to {OUTPUT_FILE}")


