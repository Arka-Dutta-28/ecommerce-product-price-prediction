import torch
import torch.nn as nn
from transformers import AutoModel
from torchvision import models


TEXT_EMBEDDING_DIM =768 
IMAGE_EMBEDDING_DIM =2048 
TABULAR_FEATURE_DIM =2 

class MultimodalPricePredictor(nn.Module):
    def __init__(self, text_model_name='bert-base-uncased', image_model_name='resnet50'):
        super().__init__()
        
        self.text_encoder =AutoModel.from_pretrained(text_model_name)
        vision_model = models.__dict__[image_model_name](weights="DEFAULT")
        self.image_encoder = nn.Sequential(*list(vision_model.children())[:-1])
        
        for param in self.text_encoder.parameters():
            param.requires_grad = True
        for param in self.image_encoder.parameters():
            param.requires_grad = True

        TOTAL_INPUT_DIM = TEXT_EMBEDDING_DIM + IMAGE_EMBEDDING_DIM + TABULAR_FEATURE_DIM
        
        self.regression_head = nn.Sequential(
            nn.Linear(TOTAL_INPUT_DIM, 1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 1)
        )

    def forward(self, input_ids, attention_mask, pixel_values, tabular_features):
        text_output = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        text_embedding = text_output.pooler_output 

        image_features = self.image_encoder(pixel_values)
        image_embedding = image_features.view(image_features.size(0), -1) 

        fused_features = torch.cat(
            [text_embedding, image_embedding, tabular_features], 
            dim=1
        )
        
        log_price_prediction = self.regression_head(fused_features)
        
        return log_price_prediction.squeeze(1)