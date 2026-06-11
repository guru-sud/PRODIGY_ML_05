# Food Recognition & Calorie Estimation 🍕

CNN model to recognize food items and estimate calorie content using Transfer Learning (ResNet18).

## Dataset
Food-101: https://www.kaggle.com/dansbecker/food-101

## Food Classes & Calories (per 100g)
| Food | Calories |
|------|----------|
| Pizza | 266 kcal |
| Hamburger | 295 kcal |
| Sushi | 143 kcal |
| Donuts | 452 kcal |
| Fried Rice | 163 kcal |
| Ice Cream | 207 kcal |
| Pancakes | 227 kcal |
| Ramen | 436 kcal |
| Steak | 271 kcal |
| Caesar Salad | 90 kcal |

## How to Run
```bash
venv\Scripts\activate
cd src
python download_data.py   # Download dataset
python train.py           # Train model
python evaluate.py        # Evaluate
```

## Model
- Architecture: ResNet18 (Transfer Learning)
- Framework: PyTorch
- Input: 224x224 RGB images
- Output: 10 food classes + calorie info